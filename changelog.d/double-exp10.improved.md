`exp10` of a double is exact for whole powers of ten in every target. It was off by up to several hundred units in the last place, so `exp10(15.0)` gave `999999999999998.6`.
