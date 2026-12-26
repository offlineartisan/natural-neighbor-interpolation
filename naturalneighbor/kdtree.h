#ifndef KDTREE_H_
#define KDTREE_H_

#include <algorithm>
#include <exception>
#include <limits>
#include <vector>

#include "geometry.h"

namespace kdtree {

// TODO: make this a public member type of kdtree
struct QueryResult {
    double value;
    double distance;
};

template <typename Data, typename Point = geometry::Point<double, 3>>
class kdtree {
public:
    kdtree() {}
    virtual ~kdtree() {}

    void add(Point point, Data data) {
        m_items.push_back(InputItem(point, data));
    }

    void build() {
        m_tree.clear();
        if (!m_items.empty()) {
            m_tree.reserve(m_items.size());
            build_range(0, m_items.size(), 0);
        }
    }

    QueryResult nearest_iterative(const Point &query) const {
        if (m_tree.empty()) {
            throw std::exception {};
        }

        double best_dist = std::numeric_limits<double>::infinity();
        double value_sum = 0.0;
        std::size_t num_contributions = 0;

        struct StackEntry {
            double dist_sq;
            int node_idx;
        };

        // Fixed stack covers balanced trees up to 2^128 nodes without heap allocation.
        StackEntry fixed_stack[128];
        std::size_t sp = 0;
        std::vector<StackEntry> overflow_stack;

        int cur_idx = 0;
        for (;;) {
            while (cur_idx >= 0) {
                const FlatNode &node = m_tree[static_cast<std::size_t>(cur_idx)];
                const double d = query.comparable_distance(node.split);
                if (d < best_dist || num_contributions == 0) {
                    best_dist = d;
                    value_sum = node.data;
                    num_contributions = 1;
                } else if (d == best_dist) {
                    value_sum += node.data;
                    ++num_contributions;
                }

                const double dx = query[node.axis] - node.split[node.axis];
                const int near_idx = (dx <= 0.0) ? node.left : node.right;
                const int far_idx = (dx <= 0.0) ? node.right : node.left;

                if (far_idx >= 0) {
                    const double dx2 = dx * dx;
                    if (dx2 <= best_dist) {
                        if (sp < 128) {
                            fixed_stack[sp++] = StackEntry {dx2, far_idx};
                        } else {
                            overflow_stack.push_back(StackEntry {dx2, far_idx});
                        }
                    }
                }
                cur_idx = near_idx;
            }

            if (!overflow_stack.empty()) {
                StackEntry top = overflow_stack.back();
                overflow_stack.pop_back();
                if (top.dist_sq <= best_dist) {
                    cur_idx = top.node_idx;
                }
            } else if (sp > 0) {
                StackEntry top = fixed_stack[--sp];
                if (top.dist_sq <= best_dist) {
                    cur_idx = top.node_idx;
                }
            } else {
                break;
            }
        }

        const double best_val = (num_contributions == 1)
                ? value_sum
                : value_sum / static_cast<double>(num_contributions);
        return QueryResult {best_val, best_dist};
    }

private:
    struct InputItem {
        Point split;
        Data data;
        InputItem(const Point &g, const Data &d) : split(g), data(d) {}
    };

    struct FlatNode {
        Point split;
        Data data;
        int left;
        int right;
        int axis;
    };

    struct SortByAxis {
        explicit SortByAxis(int dim) : m_dimension(dim) {}
        bool operator()(const InputItem &lhs, const InputItem &rhs) const {
            return lhs.split[m_dimension] < rhs.split[m_dimension];
        }
        int m_dimension;
    };

    std::vector<InputItem> m_items;
    std::vector<FlatNode> m_tree;

    int build_range(std::size_t begin, std::size_t end, int depth) {
        if (begin >= end) {
            return -1;
        }
        const int axis = depth % 3;  // TODO: generalize over dimensions
        const std::size_t median = begin + (end - begin) / 2;
        std::nth_element(
                m_items.begin() + static_cast<std::ptrdiff_t>(begin),
                m_items.begin() + static_cast<std::ptrdiff_t>(median),
                m_items.begin() + static_cast<std::ptrdiff_t>(end),
                SortByAxis(axis));

        const int my_idx = static_cast<int>(m_tree.size());
        m_tree.push_back(FlatNode {
            m_items[median].split,
            m_items[median].data,
            -1,
            -1,
            axis
        });

        const int left_idx = build_range(begin, median, depth + 1);
        const int right_idx = build_range(median + 1, end, depth + 1);
        m_tree[static_cast<std::size_t>(my_idx)].left = left_idx;
        m_tree[static_cast<std::size_t>(my_idx)].right = right_idx;
        return my_idx;
    }
};

} // namespace kdtree

#endif
