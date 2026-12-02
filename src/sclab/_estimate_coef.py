"""Coefficients of sclab._estimate's models: bytes and seconds per quantity.

Written by benchmarks/step_resources.py fit (native, single-threaded).
"""

# fmt: off
COEF: dict[str, tuple[dict[str, float], dict[str, float]]] = {
    'qc': ({'1': 2746000.0, 'nnz': 17.0, 'obs': 58.65}, {'1': 0.104, 'nnz': 2.713e-08}),
    'preprocess': ({'nnz': 5.014, 'nnz_kept': 10.81, 'vars': 1228.0}, {'1': 0.1524, 'nnz': 1.174e-07, 'nnz_kept': 2.118e-08, 'obs_vars': 4.892e-10}),
    'pca': ({'nnz': 3.297}, {'1': 2.465, 'nnz_w': 2.989e-08}),
    'neighbors': ({'1': 5697000.0, 'obs': 1905.0}, {'1': 0.04837, 'obs_k': 8.342e-07, 'obs2_d': 2.13e-10}),
    'neighbors_bbknn': ({'1': 7335000.0, 'obs': 6711.0}, {'1': 0.22, 'obs_k': 2.194e-06, 'obs2_d': 2.635e-10}),
    'umap': ({'1': 2323000.0, 'obs': 4863.0, 'edges': 2.706}, {'1': 4.738, 'obs': 0.0003194}),
    'cluster': ({'1': 3066000.0, 'obs': 860.7, 'edges': 204.3}, {'edges': 3.225e-06}),
    'integration_cca': ({'1': 30210000.0, 'nnz': 36.0, 'obs_w': 0.286}, {'1': 0.7033, 'nnz': 2.878e-07}),
    'integration_harmony': ({'1': 1207000.0, 'nnz': 229.5}, {'obs_w': 5.2e-05}),
    'integration_rpca': ({'1': 247300000.0, 'nnz': 7.85, 'obs_w': 2.764}, {'1': 4.132, 'obs_w': 2.063e-07}),
    'integration_cca_anchors': ({'1': 41730000.0, 'nnz': 8.998, 'obs_w': 11.26}, {'obs_w': 5.858e-07, 'pairs': 1.017e-08}),
    'integration_mcca': ({'1': 20680000.0, 'nnz': 28.07}, {'nnz': 1.606e-06, 'pairs': 2.157e-09}),
    'integration_procrustes': ({'1': 31430000.0, 'nnz': 23.18}, {'1': 0.7948, 'nnz': 3.327e-07}),
    'doublet_detection_scrublet': ({'nnz': 39.74, 'obs': 29960.0}, {'1': 2.962, 'nnz': 3.033e-07, 'obs2': 2.515e-08}),
    'differential_expression_wilcoxon': ({'1': 95770000.0, 'nnz': 19.77, 'obs_g': 73.4}, {'1': 7.052, 'nnz_g': 1.76e-07}),
    'differential_expression_t-test': ({'1': 42940000.0, 'nnz': 19.88, 'obs_g': 18.24}, {'1': 1.14, 'nnz_g': 5.3e-08}),
    'differential_expression_logreg': ({'1': 28430000.0, 'nnz': 20.14, 'obs_g': 23.91}, {'1': 1.585, 'nnz_g': 7.444e-08}),
    'differential_expression_pseudobulk_limma': ({'1': 69170000.0, 'nnz': 39.86}, {'nnz': 5.717e-08, 'vars_s': 9.123e-06}),
    'differential_expression_pseudobulk_edger': ({'1': 94640000.0, 'nnz': 39.38}, {'nnz': 4.391e-08, 'vars_s': 5.147e-05}),
    'differential_expression_pseudobulk_deseq2': ({'1': 18610000.0, 'nnz': 37.83}, {'1': 18.47, 'vars_sc': 0.0001344}),
}
