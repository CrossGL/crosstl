# CrossTL translation matrix: Rust to HLSL

Measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Rust probe whose feature HLSL has too straight to HLSL, and dxc checked the result. The harness recorded compute probe verdicts (449 on vulkan-lavapipe). [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 100.0 %: 506 supported, 0 refused, 0 wrong, 0 untested.

## Gaps

<details>
<summary>31 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, it reads a clock or a ray query, which no second run repeats` (31): `RayQuery::confirm_intersection`, `RayQuery::get_candidate_intersection_barycentrics`, `RayQuery::get_candidate_intersection_front_face`, `RayQuery::get_candidate_intersection_geometry_index`, `RayQuery::get_candidate_intersection_instance_custom_index`, `RayQuery::get_candidate_intersection_instance_id`, `RayQuery::get_candidate_intersection_object_ray_direction`, `RayQuery::get_candidate_intersection_object_ray_origin`, `RayQuery::get_candidate_intersection_object_to_world`, `RayQuery::get_candidate_intersection_primitive_index`, `RayQuery::get_candidate_intersection_shader_binding_table_record_offset`, `RayQuery::get_candidate_intersection_t`, `RayQuery::get_candidate_intersection_type`, `RayQuery::get_committed_intersection_barycentrics`, `RayQuery::get_committed_intersection_front_face`, `RayQuery::get_committed_intersection_geometry_index`, `RayQuery::get_committed_intersection_instance_custom_index`, `RayQuery::get_committed_intersection_instance_id`, `RayQuery::get_committed_intersection_object_ray_direction`, `RayQuery::get_committed_intersection_object_ray_origin`, `RayQuery::get_committed_intersection_object_to_world`, `RayQuery::get_committed_intersection_primitive_index`, `RayQuery::get_committed_intersection_shader_binding_table_record_offset`, `RayQuery::get_committed_intersection_t`, `RayQuery::get_committed_intersection_type`, `RayQuery::get_ray_flags`, `RayQuery::get_ray_t_min`, `RayQuery::get_world_ray_direction`, `RayQuery::get_world_ray_origin`, `RayQuery::proceed`, `RayQuery::terminate`

</details>
