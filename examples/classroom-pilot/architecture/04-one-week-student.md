# Cache conflicts · One-week transfer

Work on each problem in order.
Work individually using only the problem statement and blank scratch paper. Write your prediction and the steps that justify it.

## Problem 1

Two initially empty caches each hold four blocks. Cache D is direct-mapped with four lines, indexed by block number modulo 4. Cache S has two sets of two lines each, indexed by block number modulo 2. On a miss, use a free line in the set if available, otherwise evict its least recently used block. Both caches read blocks 0, 4, 1, 0. Predict the final read in each cache and trace where the competing blocks go.

## Problem 2

Start with an empty, four-line direct-mapped cache. Each read names a block, and block n maps to line n modulo 4. A loop reads blocks A, B, C, A. Currently A=6, B=10 and C=14. Each proposed layout starts from an empty cache. The first moves only B to block 11. The second moves only A to block 7, including its final read. Which layout makes the final A a hit? Justify both predictions using line contents.
