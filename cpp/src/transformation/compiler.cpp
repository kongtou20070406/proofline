#include "proofline/compiler.hpp"
#include "product_order.hpp"
#include "proofline/formula.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace proofline::compiler {
const expression::Expression&
default_contraction() {
    using expression::input;
    static const expression::Expression builtin =
        (2 * input("factor") * input("macs") + input("adds"))
            .compile()
            .bind(std::array<std::string, 3>{"macs", "factor", "adds"});
    return builtin;
}

namespace {

struct Interval {
    double work{};
    double elements{};
    Index split{};
};

double
elements(Dimension rows, Dimension columns) {
    return static_cast<double>(rows) * static_cast<double>(columns);
}

} // namespace

double
detail::multiply_work(
    const expression::Expression& contraction,
    Dimension m,
    Dimension k,
    Dimension n,
    Dimension batch
) {
    const double macs = elements(m, k) * elements(n, batch);
    const double work = contraction.evaluate(std::array{macs, 1.0, 0.0});
    if (work < 0.0) {
        throw std::invalid_argument("contraction formula produced negative work");
    }
    return work;
}

namespace {

// A fixed chain and price function define the cache lifetime. Repeated
// widths make many independent cuts use the same (M,K,N). Cache only when
// the cube of distinct widths fits in the DP space bound. Fill on demand:
// an unreachable shape might lie outside a user formula's domain.
template <typename Price>
class ProductCosts {
public:
    ProductCosts(std::span<const Dimension> dimensions, const Price& price)
        : dimensions_(dimensions),
          price_(price) {
        if (dimensions.size() <= 4) {
            return;
        }
        const Index n = dimensions.size() - 1;
        std::vector<Dimension> unique;
        ids_.reserve(dimensions.size());
        for (const Dimension dim : dimensions) {
            const auto found = std::find(unique.begin(), unique.end(), dim);
            ids_.push_back(static_cast<Index>(found - unique.begin()));
            if (found == unique.end()) {
                unique.push_back(dim);
                width_ = unique.size();
                if (width_ > n * n / width_ / width_) {
                    return;
                }
            }
        }
        costs_.assign(width_ * width_ * width_, -1.0);
    }

    double
    operator()(Index i, Index k, Index j) {
        const auto compute = [&] { return price_(dimensions_[i], dimensions_[k], dimensions_[j]); };
        if (costs_.empty()) {
            return compute();
        }
        double& cached = costs_[(ids_[i] * width_ + ids_[k]) * width_ + ids_[j]];
        if (cached < 0)
            cached = compute();
        return cached;
    }

private:
    std::span<const Dimension> dimensions_;
    const Price& price_;
    std::vector<Index> ids_;
    std::vector<double> costs_;
    Index width_{};
};

void
check_write_cost(double cost) {
    if (!std::isfinite(cost) || cost < 0.0) {
        throw std::invalid_argument("write_cost must be a nonnegative finite cost per element");
    }
}

template <typename Costs>
ChainPlan
order(std::span<const Dimension> dimensions, double write_cost, Costs& costs, Dimension batch) {
    check_write_cost(write_cost);
    if (dimensions.size() <= 2) {
        return {};
    }
    const Index n = dimensions.size() - 1;
    if (n > std::vector<Interval>().max_size() / n) {
        throw std::length_error("matrix chain exceeds the addressable interval table");
    }

    // For [i,j], all possible splits write the same output. Penalize the
    // materialized intermediates inside each child, not that common output.
    std::vector<Interval> table(n * n);
    const auto at = [&](Index i, Index j) -> Interval& { return table[i * n + j]; };
    for (Index length = 2; length <= n; ++length) {
        for (Index i = 0; i + length <= n; ++i) {
            const Index j = i + length - 1;
            double best = std::numeric_limits<double>::infinity();
            for (Index k = i; k < j; ++k) {
                const Interval& left = at(i, k);
                const Interval& right = at(k + 1, j);
                const double work = left.work + right.work + costs(i, k + 1, j + 1);
                const double written = left.elements + right.elements;
                const double cost = work + write_cost * written;
                // Stable tie break: first split, as in the original rewrite family.
                if (cost < best) {
                    best = cost;
                    at(i, j) = {
                        work,
                        written
                            + static_cast<double>(batch)
                                  * elements(dimensions[i], dimensions[j + 1]),
                        k
                    };
                }
            }
            if (!std::isfinite(best)) {
                throw std::overflow_error("matrix chain cost exceeds double precision range");
            }
        }
    }
    ChainPlan plan;
    plan.work = at(0, n - 1).work;
    plan.written_elements = at(0, n - 1).elements;
    plan.steps.reserve(n - 1);

    // Postorder with an explicit stack: a strongly skewed optimal tree should
    // not consume the host call stack.
    struct Visit {
        Index first;
        Index last;
        bool emit;
    };

    std::vector<Visit> stack{{0, n - 1, false}};
    std::vector<Index> slots;
    while (!stack.empty()) {
        const auto [i, j, emit] = stack.back();
        stack.pop_back();
        if (i == j) {
            slots.push_back(i);
        } else if (emit) {
            const Index right = slots.back();
            slots.pop_back();
            const Index left = slots.back();
            slots.back() = n + plan.steps.size();
            plan.steps.emplace_back(left, right);
        } else {
            const Index k = at(i, j).split;
            stack.push_back({i, j, true});
            stack.push_back({k + 1, j, false});
            stack.push_back({i, k, false});
        }
    }
    return plan;
}
} // namespace

ChainPlan
matrix_chain(
    std::span<const Dimension> dimensions,
    double write_cost,
    const expression::Expression& contraction,
    Dimension batch
) {
    const auto price = [&](Dimension m, Dimension k, Dimension n) {
        return detail::multiply_work(contraction, m, k, n, batch);
    };
    ProductCosts costs(dimensions, price);
    return order(dimensions, write_cost, costs, batch);
}

std::vector<Edge>
detail::order_products(std::span<const Dimension> dimensions, const Price& price) {
    ProductCosts costs(dimensions, price);
    return order(dimensions, 0., costs, 1).steps;
}

std::vector<Edge>
detail::order_intervals(std::span<const Dimension> dimensions, const IntervalPrice& price) {
    return order(dimensions, 0., price, 1).steps;
}

namespace {
template <class Operand>
std::vector<ProductTree>
forest(std::span<const Operand> products) {
    std::vector<bool> internal(products.size());
    for (Index i = 0; i < products.size(); ++i) {
        const Operand& parent = products[i];
        const auto connect = [&](std::optional<Index> child, bool left) {
            if (!child) {
                return;
            }
            if (*child >= i || internal[*child]) {
                throw std::invalid_argument(
                    "product operands require single-use topological children"
                );
            }
            if constexpr (std::is_same_v<Operand, Product>) {
                const Product& product = products[*child];
                if (product.rows != (left ? parent.rows : parent.inner)
                    || product.columns != (left ? parent.inner : parent.columns)
                    || product.batch != parent.batch)
                    throw std::invalid_argument("product operand shape or batch mismatch");
            }
            internal[*child] = true;
        };
        connect(parent.left, true);
        connect(parent.right, false);
    }

    std::vector<ProductTree> trees;
    std::vector<Edge> stack;
    for (Index i = products.size(); i-- > 0;) {
        if (internal[i] || (!products[i].left && !products[i].right)) {
            continue;
        }
        ProductTree& tree = trees.emplace_back();
        tree.root = i;
        if constexpr (std::is_same_v<Operand, Product>)
            tree.dimensions.push_back(products[i].rows);
        const auto push_product = [&](Index id) {
            tree.members.push_back(id);
            stack.emplace_back(id, 1);
            stack.emplace_back(id, 0);
        };
        push_product(i);
        while (!stack.empty()) {
            const auto [id, side] = stack.back();
            stack.pop_back();
            const Operand& node = products[id];
            const std::optional<Index> child = side == 0 ? node.left : node.right;
            if (child) {
                push_product(*child);
            } else {
                tree.leaves.emplace_back(id, side);
                if constexpr (std::is_same_v<Operand, Product>)
                    tree.dimensions.push_back(side == 0 ? node.inner : node.columns);
            }
        }
    }
    return trees;
}

} // namespace

std::vector<ProductTree>
detail::product_forest(std::span<const Product> products) {
    return forest(products);
}

std::vector<ProductTree>
detail::product_forest(std::span<const ProductLinks> products) {
    return forest(products);
}

std::vector<ProductTree>
plan_products(
    std::span<const Product> products,
    double write_cost,
    const expression::Expression& contraction
) {
    check_write_cost(write_cost);
    auto trees = detail::product_forest(products);
    for (auto& tree : trees) {
        for (const Index id : tree.members) {
            const Product& product = products[id];
            tree.original_work += detail::multiply_work(
                contraction,
                product.rows,
                product.inner,
                product.columns,
                product.batch
            );
            tree.original_written_elements +=
                static_cast<double>(product.batch) * elements(product.rows, product.columns);
        }
        tree.plan =
            matrix_chain(tree.dimensions, write_cost, contraction, products[tree.root].batch);
    }
    return trees;
}

ConvolutionCost
convolution_cost(
    Dimension batch,
    Dimension channels_in,
    Dimension channels_out,
    Dimension height,
    Dimension width,
    double element_bytes,
    Dimension channel_tile,
    double fft_butterfly_cost,
    double complex_multiply_cost
) {
    // Winograd F(2x2,3x3): 16 transformed products on each 2x2 output
    // tile plus B^T d B, G g G^T and A^T M A transforms.
    const double tiles =
        static_cast<double>(batch) * elements(height / 2 + height % 2, width / 2 + width % 2);
    const double cin = static_cast<double>(channels_in);
    const double cout = static_cast<double>(channels_out);
    const double transform = 32 * cin * tiles + 16 * cin * cout + 24 * cout * tiles;
    const double block = static_cast<double>(std::min(channels_in, channel_tile))
                         + static_cast<double>(std::min(channels_out, channel_tile));
    const double hw = std::max(elements(height, width), 4.0);
    const double fft = fft_butterfly_cost * hw * std::log2(hw) * (cin + cout)
                       + complex_multiply_cost * hw * cin * cout;
    return {
        32 * cin * cout * tiles + transform,
        16 * block * element_bytes,
        static_cast<double>(batch) * fft
    };
}

} // namespace proofline::compiler
