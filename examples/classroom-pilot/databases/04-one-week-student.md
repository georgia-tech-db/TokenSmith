# B+ tree splits · One-week transfer

Work on each problem in order.
Work individually using only the problem statement and blank scratch paper. Write your prediction and the steps that justify it.

## Problem 1

Use bottom-up B+ tree insertion with no sibling redistribution. An index has three levels. Its root has 5 children. Internal nodes can have at most 5 children, including the root. Child A has 5 leaf children and child B has 4. Compare two independent inserts starting from this snapshot. One splits a leaf under A and the other splits a leaf under B. Which insert adds a level? Trace child counts on both paths.

## Problem 2

Use bottom-up B+ tree insertion with no sibling redistribution. A trace claims that one insertion split a leaf, its parent, and the root, which added a level. Before insertion the parent reportedly held 3 of 4 separator keys and the root held 4 of 4. Can all of these entries be correct? Keeping the leaf split, capacities and root entry fixed, give the smallest change to the parent’s reported starting count that makes the trace possible.
