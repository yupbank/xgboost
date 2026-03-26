/**
 * Copyright 2017-2026, XGBoost Contributors
 */
#include "shap.h"

#include <algorithm>      // for copy, fill
#include <array>          // for array
#include <cmath>          // for abs
#include <cstdint>        // for uint32_t
#include <limits>         // for numeric_limits
#include <mutex>          // for mutex
#include <type_traits>    // for remove_const_t
#include <unordered_map>  // for unordered_map
#include <vector>         // for vector

#include "../../common/threading_utils.h"  // for ParallelFor
#include "../../gbm/gbtree_model.h"        // for GBTreeModel
#include "../../tree/tree_view.h"          // for ScalarTreeView
#include "../data_accessor.h"              // for GHistIndexMatrixView
#include "../predict_fn.h"                 // for GetTreeLimit
#include "dmlc/omp.h"                      // for omp_get_thread_num
#include "xgboost/base.h"                  // for bst_omp_uint
#include "xgboost/logging.h"               // for CHECK
#include "xgboost/tree_model.h"            // for MTNotImplemented

namespace xgboost::interpretability {
namespace {
void ValidateTreeWeights(std::vector<float> const *tree_weights, bst_tree_t tree_end) {
  if (tree_weights == nullptr) {
    return;
  }
  CHECK_GE(tree_weights->size(), static_cast<std::size_t>(tree_end));
}

float FillNodeMeanValues(tree::ScalarTreeView const &tree, bst_node_t nidx,
                         std::vector<float> *mean_values) {
  float result;
  auto &node_mean_values = *mean_values;
  if (tree.IsLeaf(nidx)) {
    result = tree.LeafValue(nidx);
  } else {
    result = FillNodeMeanValues(tree, tree.LeftChild(nidx), mean_values) *
             tree.Stat(tree.LeftChild(nidx)).sum_hess;
    result += FillNodeMeanValues(tree, tree.RightChild(nidx), mean_values) *
              tree.Stat(tree.RightChild(nidx)).sum_hess;
    result /= tree.Stat(nidx).sum_hess;
  }
  node_mean_values[nidx] = result;
  return result;
}

void FillNodeMeanValues(tree::ScalarTreeView const &tree, std::vector<float> *mean_values) {
  auto n_nodes = tree.Size();
  if (static_cast<decltype(n_nodes)>(mean_values->size()) == n_nodes) {
    return;
  }
  mean_values->resize(n_nodes);
  FillNodeMeanValues(tree, 0, mean_values);
}

void CalculateApproxContributions(tree::ScalarTreeView const &tree, RegTree::FVec const &feats,
                                  std::vector<float> *mean_values,
                                  std::vector<bst_float> *out_contribs) {
  CHECK_EQ(out_contribs->size(), feats.Size() + 1);
  CHECK_GT(mean_values->size(), 0U);
  bst_feature_t split_index = 0;
  float node_value = (*mean_values)[0];
  out_contribs->back() += node_value;
  if (tree.IsLeaf(RegTree::kRoot)) {
    return;
  }

  bst_node_t nidx = RegTree::kRoot;
  auto const &cats = tree.GetCategoriesMatrix();
  while (!tree.IsLeaf(nidx)) {
    split_index = tree.SplitIndex(nidx);
    nidx = predictor::GetNextNode<true, true>(tree, nidx, feats.GetFvalue(split_index),
                                              feats.IsMissing(split_index), cats);
    auto new_value = (*mean_values)[nidx];
    (*out_contribs)[split_index] += new_value - node_value;
    node_value = new_value;
  }
  (*out_contribs)[split_index] += tree.LeafValue(nidx) - node_value;
}

struct PathElement {
  int feature_index;
  float zero_fraction;
  float one_fraction;
  float pweight;
  PathElement() = default;
  PathElement(int i, float z, float o, float w)
      : feature_index(i), zero_fraction(z), one_fraction(o), pweight(w) {}
};

void ExtendPath(PathElement *unique_path, std::uint32_t unique_depth, float zero_fraction,
                float one_fraction, int feature_index) {
  unique_path[unique_depth].feature_index = feature_index;
  unique_path[unique_depth].zero_fraction = zero_fraction;
  unique_path[unique_depth].one_fraction = one_fraction;
  unique_path[unique_depth].pweight = (unique_depth == 0 ? 1.0f : 0.0f);
  for (int i = static_cast<int>(unique_depth) - 1; i >= 0; --i) {
    unique_path[i + 1].pweight +=
        one_fraction * unique_path[i].pweight * (i + 1) / static_cast<float>(unique_depth + 1);
    unique_path[i].pweight = zero_fraction * unique_path[i].pweight * (unique_depth - i) /
                             static_cast<float>(unique_depth + 1);
  }
}

void UnwindPath(PathElement *unique_path, std::uint32_t unique_depth, std::uint32_t path_index) {
  auto const one_fraction = unique_path[path_index].one_fraction;
  auto const zero_fraction = unique_path[path_index].zero_fraction;
  float next_one_portion = unique_path[unique_depth].pweight;

  for (int i = static_cast<int>(unique_depth) - 1; i >= 0; --i) {
    if (one_fraction != 0.0f) {
      auto const tmp = unique_path[i].pweight;
      unique_path[i].pweight =
          next_one_portion * (unique_depth + 1) / static_cast<float>((i + 1) * one_fraction);
      next_one_portion = tmp - unique_path[i].pweight * zero_fraction * (unique_depth - i) /
                                   static_cast<float>(unique_depth + 1);
    } else {
      unique_path[i].pweight = unique_path[i].pweight * (unique_depth + 1) /
                               static_cast<float>(zero_fraction * (unique_depth - i));
    }
  }

  for (auto i = path_index; i < unique_depth; ++i) {
    unique_path[i].feature_index = unique_path[i + 1].feature_index;
    unique_path[i].zero_fraction = unique_path[i + 1].zero_fraction;
    unique_path[i].one_fraction = unique_path[i + 1].one_fraction;
  }
}

float UnwoundPathSum(PathElement const *unique_path, std::uint32_t unique_depth,
                     std::uint32_t path_index) {
  auto const one_fraction = unique_path[path_index].one_fraction;
  auto const zero_fraction = unique_path[path_index].zero_fraction;
  float next_one_portion = unique_path[unique_depth].pweight;
  float total = 0.0f;
  for (int i = static_cast<int>(unique_depth) - 1; i >= 0; --i) {
    if (one_fraction != 0.0f) {
      auto const tmp =
          next_one_portion * (unique_depth + 1) / static_cast<float>((i + 1) * one_fraction);
      total += tmp;
      next_one_portion =
          unique_path[i].pweight -
          tmp * zero_fraction * ((unique_depth - i) / static_cast<float>(unique_depth + 1));
    } else if (zero_fraction != 0.0f) {
      total += (unique_path[i].pweight / zero_fraction) /
               ((unique_depth - i) / static_cast<float>(unique_depth + 1));
    } else {
      CHECK_EQ(unique_path[i].pweight, 0.0f) << "Unique path " << i << " must have zero weight";
    }
  }
  return total;
}

void TreeShap(tree::ScalarTreeView const &tree, RegTree::FVec const &feat, float *phi,
              bst_node_t nidx, std::uint32_t unique_depth, PathElement *parent_unique_path,
              float parent_zero_fraction, float parent_one_fraction, int parent_feature_index,
              int condition, std::uint32_t condition_feature, float condition_fraction) {
  if (condition_fraction == 0.0f) {
    return;
  }

  PathElement *unique_path = parent_unique_path + unique_depth + 1;
  std::copy(parent_unique_path, parent_unique_path + unique_depth + 1, unique_path);
  if (condition == 0 || condition_feature != static_cast<std::uint32_t>(parent_feature_index)) {
    ExtendPath(unique_path, unique_depth, parent_zero_fraction, parent_one_fraction,
               parent_feature_index);
  }

  auto const split_index = tree.SplitIndex(nidx);
  if (tree.IsLeaf(nidx)) {
    for (std::uint32_t i = 1; i <= unique_depth; ++i) {
      auto const w = UnwoundPathSum(unique_path, unique_depth, i);
      auto const &el = unique_path[i];
      phi[el.feature_index] +=
          w * (el.one_fraction - el.zero_fraction) * tree.LeafValue(nidx) * condition_fraction;
    }
    return;
  }

  auto const &cats = tree.GetCategoriesMatrix();
  auto hot_index = predictor::GetNextNode<true, true>(tree, nidx, feat.GetFvalue(split_index),
                                                      feat.IsMissing(split_index), cats);
  auto const cold_index =
      (hot_index == tree.LeftChild(nidx) ? tree.RightChild(nidx) : tree.LeftChild(nidx));
  auto const w = tree.Stat(nidx).sum_hess;
  auto const hot_zero_fraction = tree.Stat(hot_index).sum_hess / w;
  auto const cold_zero_fraction = tree.Stat(cold_index).sum_hess / w;
  float incoming_zero_fraction = 1.0f;
  float incoming_one_fraction = 1.0f;

  std::uint32_t path_index = 0;
  for (; path_index <= unique_depth; ++path_index) {
    if (static_cast<std::uint32_t>(unique_path[path_index].feature_index) == split_index) {
      break;
    }
  }
  if (path_index != unique_depth + 1) {
    incoming_zero_fraction = unique_path[path_index].zero_fraction;
    incoming_one_fraction = unique_path[path_index].one_fraction;
    UnwindPath(unique_path, unique_depth, path_index);
    unique_depth -= 1;
  }

  float hot_condition_fraction = condition_fraction;
  float cold_condition_fraction = condition_fraction;
  if (condition > 0 && split_index == condition_feature) {
    cold_condition_fraction = 0.0f;
    unique_depth -= 1;
  } else if (condition < 0 && split_index == condition_feature) {
    hot_condition_fraction *= hot_zero_fraction;
    cold_condition_fraction *= cold_zero_fraction;
    unique_depth -= 1;
  }

  TreeShap(tree, feat, phi, hot_index, unique_depth + 1, unique_path,
           hot_zero_fraction * incoming_zero_fraction, incoming_one_fraction, split_index,
           condition, condition_feature, hot_condition_fraction);
  TreeShap(tree, feat, phi, cold_index, unique_depth + 1, unique_path,
           cold_zero_fraction * incoming_zero_fraction, 0.0f, split_index, condition,
           condition_feature, cold_condition_fraction);
}

void CalculateContributions(tree::ScalarTreeView const &tree, RegTree::FVec const &feat,
                            std::vector<float> *mean_values, float *out_contribs, int condition,
                            std::uint32_t condition_feature) {
  if (condition == 0) {
    out_contribs[feat.Size()] += (*mean_values)[RegTree::kRoot];
  }

  auto const maxd = tree.MaxDepth() + 2;
  std::vector<PathElement> unique_path_data((maxd * (maxd + 1)) / 2);
  TreeShap(tree, feat, out_contribs, RegTree::kRoot, 0, unique_path_data.data(), 1.0f, 1.0f, -1,
           condition, condition_feature, 1.0f);
}

constexpr std::size_t kDefaultQuadratureShapPoints = 16;
constexpr std::size_t kMaxQuadratureShapPoints = 64;
constexpr double kQuadratureShapQeps = 1e-15;
constexpr double kQuadratureShapUnseen = -999.0;
struct QuadratureRule {
  std::size_t points{0};
  std::array<double, kMaxQuadratureShapPoints> nodes{};
  std::array<double, kMaxQuadratureShapPoints> weights{};
};

using QuadratureBuffer = std::array<double, kMaxQuadratureShapPoints>;

double LegendrePolynomial(std::size_t n, double x) {
  double p0 = 1.0;
  if (n == 0) {
    return p0;
  }
  double p1 = x;
  if (n == 1) {
    return p1;
  }
  for (std::size_t k = 2; k <= n; ++k) {
    double pk =
        ((2.0 * static_cast<double>(k) - 1.0) * x * p1 - (static_cast<double>(k) - 1.0) * p0) /
        static_cast<double>(k);
    p0 = p1;
    p1 = pk;
  }
  return p1;
}

double LegendreDerivative(std::size_t n, double x, double pn) {
  auto n_d = static_cast<double>(n);
  return n_d * (x * pn - LegendrePolynomial(n - 1, x)) / (x * x - 1.0);
}

QuadratureRule MakeEndpointQuadrature(std::size_t n) {
  CHECK_GE(n, 2);
  CHECK_LE(n, kMaxQuadratureShapPoints);

  QuadratureRule rule;
  rule.points = n;
  std::vector<std::pair<double, double>> nodes_weights;
  nodes_weights.reserve(n);

  for (std::size_t i = 0; i < n; ++i) {
    double theta = M_PI * (static_cast<double>(i) + 0.75) / (static_cast<double>(n) + 0.5);
    double x = std::cos(theta);
    for (std::size_t iter = 0; iter < 64; ++iter) {
      auto pn = LegendrePolynomial(n, x);
      auto dpn = LegendreDerivative(n, x, pn);
      auto dx = pn / dpn;
      x -= dx;
      if (std::abs(dx) < kQuadratureShapQeps) {
        break;
      }
    }

    auto pn = LegendrePolynomial(n, x);
    auto dpn = LegendreDerivative(n, x, pn);
    auto w = 2.0 / ((1.0 - x * x) * dpn * dpn);
    double s = 0.5 * (x + 1.0);
    double ws = 0.5 * w;
    nodes_weights.emplace_back(s * s, 2.0 * s * ws);
  }

  std::sort(nodes_weights.begin(), nodes_weights.end(),
            [](auto const &l, auto const &r) { return l.first < r.first; });
  for (std::size_t i = 0; i < n; ++i) {
    rule.nodes[i] = nodes_weights[i].first;
    rule.weights[i] = nodes_weights[i].second;
  }
  return rule;
}

QuadratureRule const &GetQuadratureRule(std::size_t n) {
  static std::mutex cache_mutex;
  static std::unordered_map<std::size_t, QuadratureRule> cache;
  std::lock_guard<std::mutex> guard{cache_mutex};
  auto it = cache.find(n);
  if (it == cache.cend()) {
    it = cache.emplace(n, MakeEndpointQuadrature(n)).first;
  }
  return it->second;
}

void ScaleInPlace(QuadratureBuffer *h_vals, double scale) {
  for (auto &v : *h_vals) {
    v *= scale;
  }
}

void AddInPlace(QuadratureBuffer *lhs, QuadratureBuffer const &rhs, std::size_t points) {
  for (std::size_t i = 0; i < points; ++i) {
    (*lhs)[i] += rhs[i];
  }
}

double ExtractQuadratureDelta(QuadratureRule const &rule, QuadratureBuffer const &h_vals,
                              double p_enter, double p_exit) {
  auto const alpha_enter = p_enter - 1.0;
  auto const alpha_exit = p_exit - 1.0;
  auto const has_enter =
      (p_enter != kQuadratureShapUnseen) && (std::abs(alpha_enter) >= kQuadratureShapQeps);
  auto const has_exit =
      (p_exit != kQuadratureShapUnseen) && (std::abs(alpha_exit) >= kQuadratureShapQeps);
  if (!has_enter && !has_exit) {
    return 0.0;
  }
  double acc = 0.0;
  for (std::size_t i = 0; i < rule.points; ++i) {
    auto const weighted_h = h_vals[i] * rule.weights[i];
    if (has_enter) {
      acc += alpha_enter * weighted_h / (1.0 + alpha_enter * rule.nodes[i]);
    }
    if (has_exit) {
      acc -= alpha_exit * weighted_h / (1.0 + alpha_exit * rule.nodes[i]);
    }
  }
  return acc;
}

bool GoesLeftQuadrature(tree::ScalarTreeView const &tree, RegTree::FVec const &feat,
                        bst_node_t nidx) {
  auto split_index = tree.SplitIndex(nidx);
  auto const &cats = tree.GetCategoriesMatrix();
  auto next = predictor::GetNextNode<true, true>(tree, nidx, feat.GetFvalue(split_index),
                                                 feat.IsMissing(split_index), cats);
  return next == tree.LeftChild(nidx);
}

double ChildWeightQuadrature(tree::ScalarTreeView const &tree, bst_node_t parent,
                             bst_node_t child) {
  auto parent_cover = tree.Stat(parent).sum_hess;
  CHECK_GT(parent_cover, 0.0f);
  return tree.Stat(child).sum_hess / parent_cover;
}

void TreeShapQuadrature(tree::ScalarTreeView const &tree, RegTree::FVec const &feat,
                        bst_node_t nidx, QuadratureRule const &rule, QuadratureBuffer const &c_vals,
                        double w_prod, std::vector<double> *p_vals, double *phi,
                        QuadratureBuffer *out_h) {
  if (tree.IsLeaf(nidx)) {
    *out_h = c_vals;
    ScaleInPlace(out_h, w_prod * tree.LeafValue(nidx));
    return;
  }

  auto split_index = tree.SplitIndex(nidx);
  auto left = tree.LeftChild(nidx);
  auto right = tree.RightChild(nidx);
  auto left_weight = ChildWeightQuadrature(tree, nidx, left);
  auto right_weight = ChildWeightQuadrature(tree, nidx, right);
  auto goes_left = GoesLeftQuadrature(tree, feat, nidx);
  auto p_old = (*p_vals)[split_index];
  QuadratureBuffer child_h{};

  auto visit_child = [&](bst_node_t child, double child_weight, bool satisfies,
                         QuadratureBuffer *out_child) {
    double p_e = 0.0;
    double p_up = 0.0;
    if (p_old == kQuadratureShapUnseen) {
      p_e = satisfies ? 1.0 / child_weight : 0.0;
      p_up = 1.0;
    } else if (std::abs(p_old) < kQuadratureShapQeps) {
      p_e = 0.0;
      p_up = 0.0;
    } else {
      p_e = satisfies ? p_old / child_weight : 0.0;
      p_up = p_old;
    }

    auto c_child = c_vals;
    auto alpha_e = p_e - 1.0;
    for (std::size_t i = 0; i < rule.points; ++i) {
      c_child[i] *= 1.0 + alpha_e * rule.nodes[i];
    }

    if (p_old != kQuadratureShapUnseen) {
      auto alpha_old = p_old - 1.0;
      if (std::abs(alpha_old) >= kQuadratureShapQeps) {
        for (std::size_t i = 0; i < rule.points; ++i) {
          c_child[i] /= 1.0 + alpha_old * rule.nodes[i];
        }
      }
    }

    (*p_vals)[split_index] = p_e;
    TreeShapQuadrature(tree, feat, child, rule, c_child, w_prod * child_weight, p_vals, phi,
                       out_child);
    (*p_vals)[split_index] = p_old;
    phi[split_index] += ExtractQuadratureDelta(rule, *out_child, p_e, p_up);
  };

  visit_child(left, left_weight, goes_left, out_h);
  visit_child(right, right_weight, !goes_left, &child_h);
  AddInPlace(out_h, child_h, rule.points);
}

void CalculateContributionsQuadrature(tree::ScalarTreeView const &tree, RegTree::FVec const &feat,
                                      QuadratureRule const &rule, std::vector<float> *mean_values,
                                      double *out_contribs, std::vector<double> *p_vals) {
  out_contribs[feat.Size()] += (*mean_values)[0];

  if (tree.IsLeaf(RegTree::kRoot)) {
    return;
  }

  QuadratureBuffer c_init{};
  std::fill_n(c_init.begin(), rule.points, 1.0);
  QuadratureBuffer h_vals{};
  TreeShapQuadrature(tree, feat, RegTree::kRoot, rule, c_init, 1.0, p_vals, out_contribs, &h_vals);
}

// ════════════════════════════════════════════════════════════════════════════════
//  V5 — Leaf-Extraction QuadratureSHAP  (float32, dynamic Q)
//
//  Uses float32 for all H-buffer and extraction work, and adapts the number
//  of quadrature points Q to the tree depth: Q = max(ceil(D/2), 2), capped
//  at 16.  Shallow trees (D≤4) use just 2-3 points; deep trees ramp up.
//  This matches V5's inner-loop cost to TreeSHAP's O(D) loops, closing the
//  performance gap on small trees while staying accurate on large ones.
// ════════════════════════════════════════════════════════════════════════════════

// Maximum quadrature points supported.
static constexpr int kV5MaxQ = 16;
static constexpr float kV5Eps = 1e-7f;
static constexpr float kV5Unseen = -999.0f;

// Pre-computed Gauss-Legendre nodes and weights on [0, 1] for N=2..16.
// Computed offline via Newton-Raphson on Legendre polynomials.
struct V5Rule {
  int n;
  float nodes[kV5MaxQ];
  float weights[kV5MaxQ];
};

// We store rules for Q=2..16.  Index with [Q-2].
static V5Rule const kV5Rules[] = {
    // Q=2
    {2,
     {0.2113248654f, 0.7886751346f},
     {0.5f, 0.5f}},
    // Q=3
    {3,
     {0.1127016654f, 0.5f, 0.8872983346f},
     {0.2777777778f, 0.4444444444f, 0.2777777778f}},
    // Q=4
    {4,
     {0.0694318442f, 0.3300094782f, 0.6699905218f, 0.9305681558f},
     {0.1739274226f, 0.3260725774f, 0.3260725774f, 0.1739274226f}},
    // Q=5
    {5,
     {0.0469100771f, 0.2307653449f, 0.5f, 0.7692346551f, 0.9530899229f},
     {0.1184634425f, 0.2393143352f, 0.2844444444f, 0.2393143352f, 0.1184634425f}},
    // Q=6
    {6,
     {0.0337652429f, 0.1693953068f, 0.3806904070f, 0.6193095930f, 0.8306046932f, 0.9662347571f},
     {0.0856622462f, 0.1803807865f, 0.2339569673f, 0.2339569673f, 0.1803807865f,
      0.0856622462f}},
    // Q=7
    {7,
     {0.0254460438f, 0.1292344072f, 0.2970774244f, 0.5f, 0.7029225756f, 0.8707655928f,
      0.9745539562f},
     {0.0647424831f, 0.1398526957f, 0.1909150253f, 0.2089795918f, 0.1909150253f, 0.1398526957f,
      0.0647424831f}},
    // Q=8
    {8,
     {0.0198550718f, 0.1016667613f, 0.2372337950f, 0.4082826788f, 0.5917173212f, 0.7627662050f,
      0.8983332387f, 0.9801449282f},
     {0.0506142681f, 0.1111905172f, 0.1568533229f, 0.1813418917f, 0.1813418917f, 0.1568533229f,
      0.1111905172f, 0.0506142681f}},
    // Q=9
    {9,
     {0.0159198802f, 0.0819844463f, 0.1933142836f, 0.3378732883f, 0.5f, 0.6621267117f,
      0.8066857164f, 0.9180155537f, 0.9840801198f},
     {0.0406371942f, 0.0903240804f, 0.1303053483f, 0.1561735385f, 0.1651196775f, 0.1561735385f,
      0.1303053483f, 0.0903240804f, 0.0406371942f}},
    // Q=10
    {10,
     {0.0130467357f, 0.0674683167f, 0.1602952159f, 0.2833023029f, 0.4255628305f, 0.5744371695f,
      0.7166976971f, 0.8397047841f, 0.9325316834f, 0.9869532643f},
     {0.0333356722f, 0.0747256746f, 0.1095431813f, 0.1346333597f, 0.1477621124f, 0.1477621124f,
      0.1346333597f, 0.1095431813f, 0.0747256746f, 0.0333356722f}},
    // Q=11
    {11,
     {0.0108856710f, 0.0564687002f, 0.1349239972f, 0.2404519353f, 0.3652284220f, 0.5f,
      0.6347715780f, 0.7595480647f, 0.8650760028f, 0.9435312998f, 0.9891143290f},
     {0.0278342835f, 0.0627901847f, 0.0931451055f, 0.1165968823f, 0.1314022722f, 0.1364625433f,
      0.1314022722f, 0.1165968823f, 0.0931451055f, 0.0627901847f, 0.0278342835f}},
    // Q=12
    {12,
     {0.0092196829f, 0.0479413719f, 0.1150486629f, 0.2063410229f, 0.3160842505f, 0.4373832957f,
      0.5626167043f, 0.6839157495f, 0.7936589771f, 0.8849513371f, 0.9520586281f, 0.9907803171f},
     {0.0235876681f, 0.0534696629f, 0.0800391643f, 0.1015837133f, 0.1167462682f, 0.1245735229f,
      0.1245735229f, 0.1167462682f, 0.1015837133f, 0.0800391643f, 0.0534696629f,
      0.0235876681f}},
    // Q=13
    {13,
     {0.0079225230f, 0.0412464778f, 0.0992088594f, 0.1788253302f, 0.2757536353f, 0.3847708421f,
      0.5f, 0.6152291579f, 0.7242463647f, 0.8211746698f, 0.9007911406f, 0.9587535222f,
      0.9920774770f},
     {0.0202681197f, 0.0460780066f, 0.0694365673f, 0.0890988639f, 0.1039080238f, 0.1131415902f,
      0.1165776985f, 0.1131415902f, 0.1039080238f, 0.0890988639f, 0.0694365673f, 0.0460780066f,
      0.0202681197f}},
    // Q=14
    {14,
     {0.0068580957f, 0.0357825581f, 0.0863993425f, 0.1563535475f, 0.2423756818f, 0.3404438155f,
      0.4459395557f, 0.5540604443f, 0.6595561845f, 0.7576243182f, 0.8436464525f, 0.9136006575f,
      0.9642174419f, 0.9931419043f},
     {0.0175597301f, 0.0400790436f, 0.0607592854f, 0.0786015836f, 0.0927691988f, 0.1025992318f,
      0.1076319267f, 0.1076319267f, 0.1025992318f, 0.0927691988f, 0.0786015836f, 0.0607592854f,
      0.0400790436f, 0.0175597301f}},
    // Q=15
    {15,
     {0.0059898045f, 0.0313024978f, 0.0758966886f, 0.1381966012f, 0.2153539554f, 0.3040570557f,
      0.4005286780f, 0.5f, 0.5994713220f, 0.6959429443f, 0.7846460446f, 0.8618033988f,
      0.9241033114f, 0.9686975022f, 0.9940101955f},
     {0.0153766210f, 0.0351830238f, 0.0535796102f, 0.0697397007f, 0.0830805029f, 0.0931265982f,
      0.0995540636f, 0.1021594594f, 0.0995540636f, 0.0931265982f, 0.0830805029f, 0.0697397007f,
      0.0535796102f, 0.0351830238f, 0.0153766210f}},
    // Q=16
    {16,
     {0.0052758165f, 0.0276143635f, 0.0671843989f, 0.1228646926f, 0.1930408166f, 0.2755168854f,
      0.3675754634f, 0.4661440949f, 0.5338559051f, 0.6324245366f, 0.7244831146f, 0.8069591834f,
      0.8771353074f, 0.9328156011f, 0.9723856365f, 0.9947241835f},
     {0.0135762297f, 0.0311267619f, 0.0475792558f, 0.0623144857f, 0.0747979945f, 0.0845782597f,
      0.0913017075f, 0.0947253052f, 0.0947253052f, 0.0913017075f, 0.0845782597f, 0.0747979945f,
      0.0623144857f, 0.0475792558f, 0.0311267619f, 0.0135762297f}},
};

// Pick Q based on tree depth: Q = max(ceil(D/2), 2), capped at 16.
inline V5Rule const &GetV5Rule(int depth) {
  int q = std::max((depth + 1) / 2, 2);
  q = std::min(q, kV5MaxQ);
  return kV5Rules[q - 2];
}

// SHAP value contribution for one feature: α · ∫₀¹ H(t)/(1+α·t) dt
inline float ExtractTermV5(float const *h, float const *qn, float const *qw, int nq, float q) {
  float alpha = q - 1.0f;
  if (std::fabs(alpha) < kV5Eps) return 0.0f;
  float s = 0.0f;
  for (int k = 0; k < nq; ++k) {
    s += qw[k] * h[k] / (1.0f + alpha * qn[k]);
  }
  return alpha * s;
}

// Fixed-size pending-feature list (avoids heap allocation in the hot path).
struct PendBuf {
  static constexpr int kCap = 64;
  bst_feature_t feat[kCap];
  float q[kCap];
  int len{0};
  void Add(bst_feature_t f, float v) {
    feat[len] = f;
    q[len] = v;
    ++len;
  }
};

// Precompute subtree_feats: sf[node * n_features + f] = 1 iff feature f
// splits somewhere in the subtree rooted at node.  Post-order DFS.
void ComputeSubtreeFeats(tree::ScalarTreeView const &tree, bst_feature_t n_features,
                         std::vector<uint8_t> *sf) {
  auto const n_nodes = tree.Size();
  sf->assign(static_cast<std::size_t>(n_nodes) * n_features, 0);
  auto *data = sf->data();

  std::vector<bst_node_t> stk;
  stk.reserve(64);
  std::vector<uint8_t> vis(n_nodes, 0);
  stk.push_back(RegTree::kRoot);
  while (!stk.empty()) {
    auto v = stk.back();
    if (tree.IsLeaf(v)) {
      stk.pop_back();
      continue;
    }
    if (!vis[v]) {
      vis[v] = 1;
      stk.push_back(tree.RightChild(v));
      stk.push_back(tree.LeftChild(v));
    } else {
      stk.pop_back();
      auto L = tree.LeftChild(v);
      auto R = tree.RightChild(v);
      auto f = tree.SplitIndex(v);
      auto *sv = data + static_cast<std::size_t>(v) * n_features;
      auto *sL = data + static_cast<std::size_t>(L) * n_features;
      auto *sR = data + static_cast<std::size_t>(R) * n_features;
      for (bst_feature_t i = 0; i < n_features; ++i) {
        sv[i] = sL[i] | sR[i];
      }
      sv[f] = 1;
    }
  }
}

// Update H buffer when descending an edge for a feature with new/old q-values.
inline void UpdateHV5(float *hc, float const *h, float const *qn, int nq, float new_q,
                      float old_q, bool first_seen) {
  float na = new_q - 1.0f;
  if (first_seen) {
    if (std::fabs(na) < kV5Eps) {
      std::copy_n(h, nq, hc);
    } else {
      for (int k = 0; k < nq; ++k) hc[k] = h[k] * (1.0f + na * qn[k]);
    }
    return;
  }
  if (std::fabs(old_q) < kV5Eps) {
    std::copy_n(h, nq, hc);
    return;
  }
  float oa = old_q - 1.0f;
  if (std::fabs(oa) < kV5Eps) {
    if (std::fabs(na) < kV5Eps) {
      std::copy_n(h, nq, hc);
    } else {
      for (int k = 0; k < nq; ++k) hc[k] = h[k] * (1.0f + na * qn[k]);
    }
  } else {
    for (int k = 0; k < nq; ++k) {
      hc[k] = h[k] * (1.0f + na * qn[k]) / (1.0f + oa * qn[k]);
    }
  }
}

// Core V5 DFS: leaf-extraction algorithm with dynamic Q and float32.
void TreeShapV5(tree::ScalarTreeView const &tree, RegTree::FVec const &feat, bst_node_t nidx,
                float *h, float wp, V5Rule const &rule, std::vector<float> *q_vals, float *phi,
                std::vector<uint8_t> const &sf, PendBuf const &pend, bst_feature_t n_features,
                float *out_h) {
  auto const nq = rule.n;
  auto const *qn = rule.nodes;
  auto const *qw = rule.weights;

  if (tree.IsLeaf(nidx)) {
    float s = tree.LeafValue(nidx) * wp;
    for (int k = 0; k < nq; ++k) out_h[k] = h[k] * s;
    for (int pi = 0; pi < pend.len; ++pi) {
      phi[pend.feat[pi]] += ExtractTermV5(out_h, qn, qw, nq, pend.q[pi]);
    }
    return;
  }

  auto split_index = tree.SplitIndex(nidx);
  auto L = tree.LeftChild(nidx);
  auto R = tree.RightChild(nidx);
  auto wL = static_cast<float>(ChildWeightQuadrature(tree, nidx, L));
  auto wR = static_cast<float>(ChildWeightQuadrature(tree, nidx, R));
  auto goes_left = GoesLeftQuadrature(tree, feat, nidx);
  auto old_q = (*q_vals)[split_index];
  bool first = (old_q == kV5Unseen);

  auto nqf = [&](float we, bool sat) -> float {
    if (first) return sat ? 1.0f / we : 0.0f;
    if (std::fabs(old_q) < kV5Eps) return 0.0f;
    return sat ? old_q / we : 0.0f;
  };
  float new_qL = nqf(wL, goes_left);
  float new_qR = nqf(wR, !goes_left);

  float hL[kV5MaxQ], hR[kV5MaxQ];
  UpdateHV5(hL, h, qn, nq, new_qL, old_q, first);
  UpdateHV5(hR, h, qn, nq, new_qR, old_q, first);

  auto const *sf_data = sf.data();
  auto sfL = sf_data + static_cast<std::size_t>(L) * n_features;
  auto sfR = sf_data + static_cast<std::size_t>(R) * n_features;

  PendBuf pendL, pendR;
  if (sfL[split_index]) pendL.Add(split_index, new_qL);
  if (sfR[split_index]) pendR.Add(split_index, new_qR);
  for (int pi = 0; pi < pend.len; ++pi) {
    auto pf = pend.feat[pi];
    auto pq = pend.q[pi];
    if (pf == split_index) continue;
    if (sfL[pf]) pendL.Add(pf, pq);
    if (sfR[pf]) pendR.Add(pf, pq);
  }

  // Descend left
  float outL[kV5MaxQ];
  (*q_vals)[split_index] = new_qL;
  TreeShapV5(tree, feat, L, hL, wp * wL, rule, q_vals, phi, sf, pendL, n_features, outL);
  (*q_vals)[split_index] = old_q;
  if (!sfL[split_index]) phi[split_index] += ExtractTermV5(outL, qn, qw, nq, new_qL);
  for (int pi = 0; pi < pend.len; ++pi) {
    auto pf = pend.feat[pi];
    if (pf != split_index && !sfL[pf]) phi[pf] += ExtractTermV5(outL, qn, qw, nq, pend.q[pi]);
  }

  // Descend right
  float outR[kV5MaxQ];
  (*q_vals)[split_index] = new_qR;
  TreeShapV5(tree, feat, R, hR, wp * wR, rule, q_vals, phi, sf, pendR, n_features, outR);
  (*q_vals)[split_index] = old_q;
  if (!sfR[split_index]) phi[split_index] += ExtractTermV5(outR, qn, qw, nq, new_qR);
  for (int pi = 0; pi < pend.len; ++pi) {
    auto pf = pend.feat[pi];
    if (pf != split_index && !sfR[pf]) phi[pf] += ExtractTermV5(outR, qn, qw, nq, pend.q[pi]);
  }

  for (int k = 0; k < nq; ++k) out_h[k] = outL[k] + outR[k];
}

// Per-tree entry point for V5.
void CalculateContributionsV5(tree::ScalarTreeView const &tree, RegTree::FVec const &feat,
                              std::vector<float> *mean_values, float *out_contribs,
                              std::vector<float> *q_vals, std::vector<uint8_t> *subtree_feats,
                              bst_feature_t n_features) {
  out_contribs[feat.Size()] += (*mean_values)[0];

  if (tree.IsLeaf(RegTree::kRoot)) {
    return;
  }

  ComputeSubtreeFeats(tree, n_features, subtree_feats);

  auto depth = tree.MaxDepth();
  auto const &rule = GetV5Rule(depth);

  float h_init[kV5MaxQ];
  std::fill_n(h_init, rule.n, 1.0f);
  float out_h[kV5MaxQ];
  std::fill(q_vals->begin(), q_vals->end(), kV5Unseen);
  PendBuf pend;
  TreeShapV5(tree, feat, RegTree::kRoot, h_init, 1.0f, rule, q_vals, out_contribs, *subtree_feats,
             pend, n_features, out_h);
}

template <typename EncAccessor, typename Fn>
void DispatchByBatchView(Context const *ctx, DMatrix *p_fmat, EncAccessor acc, Fn &&fn) {
  using AccT = std::decay_t<EncAccessor>;
  if (p_fmat->PageExists<SparsePage>()) {
    for (auto const &page : p_fmat->GetBatches<SparsePage>()) {
      predictor::SparsePageView<AccT> view{page.GetView(), page.base_rowid, acc};
      fn(view);
    }
  } else {
    auto ft = p_fmat->Info().feature_types.ConstHostVector();
    for (auto const &page : p_fmat->GetBatches<GHistIndexMatrix>(ctx, {})) {
      predictor::GHistIndexMatrixView<AccT> view{page, acc, ft};
      fn(view);
    }
  }
}

template <typename Fn>
void LaunchShap(Context const *ctx, DMatrix *p_fmat, gbm::GBTreeModel const &model, Fn &&fn) {
  if (model.Cats()->HasCategorical() && p_fmat->Cats()->NeedRecode()) {
    auto new_enc = p_fmat->Cats()->HostView();
    auto [acc, mapping] = ::xgboost::cpu_impl::MakeCatAccessor(ctx, new_enc, model.Cats());
    DispatchByBatchView(ctx, p_fmat, acc, fn);
  } else {
    DispatchByBatchView(ctx, p_fmat, NoOpAccessor{}, fn);
  }
}
}  // namespace

namespace cpu_impl {
void ShapValues(Context const *ctx, DMatrix *p_fmat, HostDeviceVector<float> *out_contribs,
                gbm::GBTreeModel const &model, bst_tree_t tree_end,
                std::vector<float> const *tree_weights, int condition, unsigned condition_feature) {
  CHECK(!model.learner_model_param->IsVectorLeaf()) << "Predict contribution" << MTNotImplemented();
  CHECK(!p_fmat->Info().IsColumnSplit())
      << "Predict contribution support for column-wise data split is not yet implemented.";
  MetaInfo const &info = p_fmat->Info();
  // number of valid trees
  tree_end = predictor::GetTreeLimit(model.trees, tree_end);
  CHECK_GE(tree_end, 0);
  ValidateTreeWeights(tree_weights, tree_end);
  auto const n_trees = static_cast<std::size_t>(tree_end);
  auto const n_threads = ctx->Threads();
  size_t const ncolumns = model.learner_model_param->num_feature + 1;
  // allocate space for (number of features + bias) times the number of rows
  std::vector<bst_float> &contribs = out_contribs->HostVector();
  contribs.resize(info.num_row_ * ncolumns * model.learner_model_param->num_output_group);
  // make sure contributions is zeroed, we could be reusing a previously allocated one
  std::fill(contribs.begin(), contribs.end(), 0);
  // initialize tree node mean values
  std::vector<std::vector<float>> mean_values(n_trees);
  common::ParallelFor(n_trees, n_threads, [&](auto i) {
    FillNodeMeanValues(model.trees[i]->HostScView(), &(mean_values[i]));
  });

  auto const n_groups = model.learner_model_param->num_output_group;
  CHECK_NE(n_groups, 0);
  auto const base_score = model.learner_model_param->BaseScore(DeviceOrd::CPU());
  auto const h_tree_groups = model.TreeGroups(DeviceOrd::CPU());
  std::vector<RegTree::FVec> feats_tloc(n_threads);
  std::vector<std::vector<bst_float>> contribs_tloc(n_threads, std::vector<bst_float>(ncolumns));

  auto device = ctx->Device().IsSycl() ? DeviceOrd::CPU() : ctx->Device();
  auto base_margin = info.base_margin_.View(device);

  auto process_view = [&](auto &&view) {
    common::ParallelFor(view.Size(), n_threads, [&](auto i) {
      auto tid = omp_get_thread_num();
      auto &feats = feats_tloc[tid];
      if (feats.Size() == 0) {
        feats.Init(model.learner_model_param->num_feature);
      }
      auto &this_tree_contribs = contribs_tloc[tid];
      auto row_idx = view.base_rowid + i;
      auto n_valid = view.DoFill(i, feats.Data().data());
      feats.HasMissing(n_valid != feats.Size());
      for (bst_target_t gid = 0; gid < n_groups; ++gid) {
        float *p_contribs = &contribs[(row_idx * n_groups + gid) * ncolumns];
        for (bst_tree_t j = 0; j < tree_end; ++j) {
          if (h_tree_groups[j] != gid) {
            continue;
          }
          std::fill(this_tree_contribs.begin(), this_tree_contribs.end(), 0);
          auto const sc_tree = model.trees[j]->HostScView();
          CalculateContributions(sc_tree, feats, &mean_values[j], this_tree_contribs.data(),
                                 condition, condition_feature);
          for (size_t ci = 0; ci < ncolumns; ++ci) {
            p_contribs[ci] +=
                this_tree_contribs[ci] * (tree_weights == nullptr ? 1 : (*tree_weights)[j]);
          }
        }
        if (base_margin.Size() != 0) {
          CHECK_EQ(base_margin.Shape(1), n_groups);
          p_contribs[ncolumns - 1] += base_margin(row_idx, gid);
        } else {
          p_contribs[ncolumns - 1] += base_score(gid);
        }
      }
      feats.Drop();
    });
  };

  LaunchShap(ctx, p_fmat, model, process_view);
}

void QuadratureShapValues(Context const *ctx, DMatrix *p_fmat,
                          HostDeviceVector<float> *out_contribs, gbm::GBTreeModel const &model,
                          bst_tree_t tree_end, std::vector<float> const *tree_weights,
                          std::size_t quadrature_points) {
  CHECK(!model.learner_model_param->IsVectorLeaf()) << "Predict contribution" << MTNotImplemented();
  CHECK(!p_fmat->Info().IsColumnSplit())
      << "Predict contribution support for column-wise data split is not yet implemented.";
  MetaInfo const &info = p_fmat->Info();
  tree_end = predictor::GetTreeLimit(model.trees, tree_end);
  CHECK_GE(tree_end, 0);
  ValidateTreeWeights(tree_weights, tree_end);
  auto const n_trees = static_cast<std::size_t>(tree_end);
  auto const n_threads = ctx->Threads();
  size_t const ncolumns = model.learner_model_param->num_feature + 1;
  std::vector<bst_float> &contribs = out_contribs->HostVector();
  contribs.resize(info.num_row_ * ncolumns * model.learner_model_param->num_output_group);
  std::fill(contribs.begin(), contribs.end(), 0.0f);

  std::vector<std::vector<float>> mean_values(n_trees);
  common::ParallelFor(n_trees, n_threads, [&](auto i) {
    FillNodeMeanValues(model.trees[i]->HostScView(), &(mean_values[i]));
  });

  auto const n_groups = model.learner_model_param->num_output_group;
  CHECK_NE(n_groups, 0);
  auto const &rule = GetQuadratureRule(quadrature_points);
  auto const base_score = model.learner_model_param->BaseScore(DeviceOrd::CPU());
  auto const h_tree_groups = model.TreeGroups(DeviceOrd::CPU());
  std::vector<RegTree::FVec> feats_tloc(n_threads);
  std::vector<std::vector<double>> contribs_tloc(n_threads, std::vector<double>(ncolumns));
  std::vector<std::vector<double>> p_vals_tloc(
      n_threads,
      std::vector<double>(model.learner_model_param->num_feature, kQuadratureShapUnseen));

  auto device = ctx->Device().IsSycl() ? DeviceOrd::CPU() : ctx->Device();
  auto base_margin = info.base_margin_.View(device);

  auto process_view = [&](auto &&view) {
    common::ParallelFor(view.Size(), n_threads, [&](auto i) {
      auto tid = omp_get_thread_num();
      auto &feats = feats_tloc[tid];
      if (feats.Size() == 0) {
        feats.Init(model.learner_model_param->num_feature);
      }
      auto &this_tree_contribs = contribs_tloc[tid];
      auto &p_vals = p_vals_tloc[tid];
      auto row_idx = view.base_rowid + i;
      auto n_valid = view.DoFill(i, feats.Data().data());
      feats.HasMissing(n_valid != feats.Size());
      for (bst_target_t gid = 0; gid < n_groups; ++gid) {
        float *p_contribs = &contribs[(row_idx * n_groups + gid) * ncolumns];
        for (bst_tree_t j = 0; j < tree_end; ++j) {
          if (h_tree_groups[j] != gid) {
            continue;
          }
          std::fill(this_tree_contribs.begin(), this_tree_contribs.end(), 0.0);
          auto const sc_tree = model.trees[j]->HostScView();
          CalculateContributionsQuadrature(sc_tree, feats, rule, &mean_values[j],
                                           this_tree_contribs.data(), &p_vals);
          auto const weight = tree_weights == nullptr ? 1.0f : (*tree_weights)[j];
          for (size_t ci = 0; ci < ncolumns; ++ci) {
            p_contribs[ci] += static_cast<float>(this_tree_contribs[ci] * weight);
          }
        }
        if (base_margin.Size() != 0) {
          CHECK_EQ(base_margin.Shape(1), n_groups);
          p_contribs[ncolumns - 1] += base_margin(row_idx, gid);
        } else {
          p_contribs[ncolumns - 1] += base_score(gid);
        }
      }
      feats.Drop();
    });
  };

  LaunchShap(ctx, p_fmat, model, process_view);
}

void V5ShapValues(Context const *ctx, DMatrix *p_fmat, HostDeviceVector<float> *out_contribs,
                  gbm::GBTreeModel const &model, bst_tree_t tree_end,
                  std::vector<float> const *tree_weights, std::size_t /*quadrature_points*/) {
  CHECK(!model.learner_model_param->IsVectorLeaf()) << "Predict contribution" << MTNotImplemented();
  CHECK(!p_fmat->Info().IsColumnSplit())
      << "Predict contribution support for column-wise data split is not yet implemented.";
  MetaInfo const &info = p_fmat->Info();
  tree_end = predictor::GetTreeLimit(model.trees, tree_end);
  CHECK_GE(tree_end, 0);
  ValidateTreeWeights(tree_weights, tree_end);
  auto const n_trees = static_cast<std::size_t>(tree_end);
  auto const n_threads = ctx->Threads();
  auto const n_features = model.learner_model_param->num_feature;
  size_t const ncolumns = n_features + 1;
  std::vector<bst_float> &contribs = out_contribs->HostVector();
  contribs.resize(info.num_row_ * ncolumns * model.learner_model_param->num_output_group);
  std::fill(contribs.begin(), contribs.end(), 0.0f);

  std::vector<std::vector<float>> mean_values(n_trees);
  common::ParallelFor(n_trees, n_threads, [&](auto i) {
    FillNodeMeanValues(model.trees[i]->HostScView(), &(mean_values[i]));
  });

  // Precompute subtree feature masks and quadrature rules for all trees.
  // This is O(n_trees * n_nodes * n_features) total but runs once, not per sample.
  std::vector<std::vector<uint8_t>> tree_sf(n_trees);
  std::vector<V5Rule const *> tree_rules(n_trees);
  common::ParallelFor(n_trees, n_threads, [&](auto i) {
    auto sc_tree = model.trees[i]->HostScView();
    ComputeSubtreeFeats(sc_tree, n_features, &tree_sf[i]);
    tree_rules[i] = &GetV5Rule(sc_tree.MaxDepth());
  });

  auto const n_groups = model.learner_model_param->num_output_group;
  CHECK_NE(n_groups, 0);
  auto const base_score = model.learner_model_param->BaseScore(DeviceOrd::CPU());
  auto const h_tree_groups = model.TreeGroups(DeviceOrd::CPU());
  std::vector<RegTree::FVec> feats_tloc(n_threads);
  std::vector<std::vector<float>> contribs_tloc(n_threads, std::vector<float>(ncolumns));
  std::vector<std::vector<float>> q_vals_tloc(
      n_threads, std::vector<float>(n_features, kV5Unseen));

  auto device = ctx->Device().IsSycl() ? DeviceOrd::CPU() : ctx->Device();
  auto base_margin = info.base_margin_.View(device);

  auto process_view = [&](auto &&view) {
    common::ParallelFor(view.Size(), n_threads, [&](auto i) {
      auto tid = omp_get_thread_num();
      auto &feats = feats_tloc[tid];
      if (feats.Size() == 0) {
        feats.Init(n_features);
      }
      auto &this_tree_contribs = contribs_tloc[tid];
      auto &q_vals = q_vals_tloc[tid];
      auto row_idx = view.base_rowid + i;
      auto n_valid = view.DoFill(i, feats.Data().data());
      feats.HasMissing(n_valid != feats.Size());
      for (bst_target_t gid = 0; gid < n_groups; ++gid) {
        float *p_contribs = &contribs[(row_idx * n_groups + gid) * ncolumns];
        for (bst_tree_t j = 0; j < tree_end; ++j) {
          if (h_tree_groups[j] != gid) {
            continue;
          }
          std::fill(this_tree_contribs.begin(), this_tree_contribs.end(), 0.0f);
          auto const sc_tree = model.trees[j]->HostScView();
          // Use precomputed subtree feats and rule
          auto const &sf = tree_sf[j];
          auto const &rule = *tree_rules[j];
          this_tree_contribs[feats.Size()] = 0.0f;  // will be set below
          // Inline the per-tree entry: add mean_values, then DFS
          this_tree_contribs[feats.Size()] += mean_values[j][0];
          if (!sc_tree.IsLeaf(RegTree::kRoot)) {
            float h_init[kV5MaxQ];
            std::fill_n(h_init, rule.n, 1.0f);
            float out_h[kV5MaxQ];
            std::fill(q_vals.begin(), q_vals.end(), kV5Unseen);
            PendBuf pend;
            TreeShapV5(sc_tree, feats, RegTree::kRoot, h_init, 1.0f, rule, &q_vals,
                       this_tree_contribs.data(), sf, pend, n_features, out_h);
          }
          auto const weight = tree_weights == nullptr ? 1.0f : (*tree_weights)[j];
          for (size_t ci = 0; ci < ncolumns; ++ci) {
            p_contribs[ci] += this_tree_contribs[ci] * weight;
          }
        }
        if (base_margin.Size() != 0) {
          CHECK_EQ(base_margin.Shape(1), n_groups);
          p_contribs[ncolumns - 1] += base_margin(row_idx, gid);
        } else {
          p_contribs[ncolumns - 1] += base_score(gid);
        }
      }
      feats.Drop();
    });
  };

  LaunchShap(ctx, p_fmat, model, process_view);
}

void ApproxFeatureImportance(Context const *ctx, DMatrix *p_fmat,
                             HostDeviceVector<float> *out_contribs, gbm::GBTreeModel const &model,
                             bst_tree_t tree_end, std::vector<float> const *tree_weights) {
  CHECK(!model.learner_model_param->IsVectorLeaf()) << "Predict contribution" << MTNotImplemented();
  CHECK(!p_fmat->Info().IsColumnSplit())
      << "Predict contribution support for column-wise data split is not yet implemented.";
  MetaInfo const &info = p_fmat->Info();
  tree_end = predictor::GetTreeLimit(model.trees, tree_end);
  CHECK_GE(tree_end, 0);
  ValidateTreeWeights(tree_weights, tree_end);
  auto const n_trees = static_cast<std::size_t>(tree_end);
  auto const n_threads = ctx->Threads();
  size_t const ncolumns = model.learner_model_param->num_feature + 1;
  std::vector<bst_float> &contribs = out_contribs->HostVector();
  contribs.resize(info.num_row_ * ncolumns * model.learner_model_param->num_output_group);
  std::fill(contribs.begin(), contribs.end(), 0);
  std::vector<std::vector<float>> mean_values(n_trees);
  common::ParallelFor(n_trees, n_threads, [&](auto i) {
    FillNodeMeanValues(model.trees[i]->HostScView(), &(mean_values[i]));
  });

  auto const n_groups = model.learner_model_param->num_output_group;
  CHECK_NE(n_groups, 0);
  auto const base_score = model.learner_model_param->BaseScore(DeviceOrd::CPU());
  auto const h_tree_groups = model.TreeGroups(DeviceOrd::CPU());
  std::vector<RegTree::FVec> feats_tloc(n_threads);
  std::vector<std::vector<bst_float>> contribs_tloc(n_threads, std::vector<bst_float>(ncolumns));

  auto device = ctx->Device().IsSycl() ? DeviceOrd::CPU() : ctx->Device();
  auto base_margin = info.base_margin_.View(device);

  auto process_view = [&](auto &&view) {
    common::ParallelFor(view.Size(), n_threads, [&](auto i) {
      auto tid = omp_get_thread_num();
      auto &feats = feats_tloc[tid];
      if (feats.Size() == 0) {
        feats.Init(model.learner_model_param->num_feature);
      }
      auto &this_tree_contribs = contribs_tloc[tid];
      auto row_idx = view.base_rowid + i;
      auto n_valid = view.DoFill(i, feats.Data().data());
      feats.HasMissing(n_valid != feats.Size());
      for (bst_target_t gid = 0; gid < n_groups; ++gid) {
        float *p_contribs = &contribs[(row_idx * n_groups + gid) * ncolumns];
        for (bst_tree_t j = 0; j < tree_end; ++j) {
          if (h_tree_groups[j] != gid) {
            continue;
          }
          std::fill(this_tree_contribs.begin(), this_tree_contribs.end(), 0);
          auto const sc_tree = model.trees[j]->HostScView();
          CalculateApproxContributions(sc_tree, feats, &mean_values[j], &this_tree_contribs);
          for (size_t ci = 0; ci < ncolumns; ++ci) {
            p_contribs[ci] +=
                this_tree_contribs[ci] * (tree_weights == nullptr ? 1 : (*tree_weights)[j]);
          }
        }
        if (base_margin.Size() != 0) {
          CHECK_EQ(base_margin.Shape(1), n_groups);
          p_contribs[ncolumns - 1] += base_margin(row_idx, gid);
        } else {
          p_contribs[ncolumns - 1] += base_score(gid);
        }
      }
      feats.Drop();
    });
  };

  LaunchShap(ctx, p_fmat, model, process_view);
}

void ShapInteractionValues(Context const *ctx, DMatrix *p_fmat,
                           HostDeviceVector<float> *out_contribs, gbm::GBTreeModel const &model,
                           bst_tree_t tree_end, std::vector<float> const *tree_weights,
                           bool approximate) {
  CHECK(!model.learner_model_param->IsVectorLeaf())
      << "Predict interaction contribution" << MTNotImplemented();
  CHECK(!p_fmat->Info().IsColumnSplit()) << "Predict interaction contribution support for "
                                            "column-wise data split is not yet implemented.";
  MetaInfo const &info = p_fmat->Info();
  auto const ngroup = model.learner_model_param->num_output_group;
  auto const ncolumns = model.learner_model_param->num_feature;
  const unsigned row_chunk = ngroup * (ncolumns + 1) * (ncolumns + 1);
  const unsigned mrow_chunk = (ncolumns + 1) * (ncolumns + 1);
  const unsigned crow_chunk = ngroup * (ncolumns + 1);

  // allocate space for (number of features^2) times the number of rows and tmp off/on contribs
  std::vector<bst_float> &contribs = out_contribs->HostVector();
  contribs.resize(info.num_row_ * ngroup * (ncolumns + 1) * (ncolumns + 1));
  HostDeviceVector<bst_float> contribs_off_hdv(info.num_row_ * ngroup * (ncolumns + 1));
  auto &contribs_off = contribs_off_hdv.HostVector();
  HostDeviceVector<bst_float> contribs_on_hdv(info.num_row_ * ngroup * (ncolumns + 1));
  auto &contribs_on = contribs_on_hdv.HostVector();
  HostDeviceVector<bst_float> contribs_diag_hdv(info.num_row_ * ngroup * (ncolumns + 1));
  auto &contribs_diag = contribs_diag_hdv.HostVector();

  // Compute the difference in effects when conditioning on each of the features on and off
  // see: Axiomatic characterizations of probabilistic and
  //      cardinal-probabilistic interaction indices
  if (approximate) {
    ApproxFeatureImportance(ctx, p_fmat, &contribs_diag_hdv, model, tree_end, tree_weights);
  } else {
    ShapValues(ctx, p_fmat, &contribs_diag_hdv, model, tree_end, tree_weights, 0, 0);
  }
  for (size_t i = 0; i < ncolumns + 1; ++i) {
    if (approximate) {
      ApproxFeatureImportance(ctx, p_fmat, &contribs_off_hdv, model, tree_end, tree_weights);
      ApproxFeatureImportance(ctx, p_fmat, &contribs_on_hdv, model, tree_end, tree_weights);
    } else {
      ShapValues(ctx, p_fmat, &contribs_off_hdv, model, tree_end, tree_weights, -1, i);
      ShapValues(ctx, p_fmat, &contribs_on_hdv, model, tree_end, tree_weights, 1, i);
    }

    for (size_t j = 0; j < info.num_row_; ++j) {
      for (std::remove_const_t<decltype(ngroup)> l = 0; l < ngroup; ++l) {
        const unsigned o_offset = j * row_chunk + l * mrow_chunk + i * (ncolumns + 1);
        const unsigned c_offset = j * crow_chunk + l * (ncolumns + 1);
        contribs[o_offset + i] = 0;
        for (size_t k = 0; k < ncolumns + 1; ++k) {
          // fill in the diagonal with additive effects, and off-diagonal with the interactions
          if (k == i) {
            contribs[o_offset + i] += contribs_diag[c_offset + k];
          } else {
            contribs[o_offset + k] = (contribs_on[c_offset + k] - contribs_off[c_offset + k]) / 2.0;
            contribs[o_offset + i] -= contribs[o_offset + k];
          }
        }
      }
    }
  }
}
}  // namespace cpu_impl
}  // namespace xgboost::interpretability
