CUDA and HIP kernel imports skip unused static methods defined inside records. A helper used only by one of those methods no longer makes an unrelated kernel fail to translate.
