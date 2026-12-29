"""Prints the numbers of one stage, or of all stages. It writes no file.

    python -m fundamentals.flow_matching.demo              # all stages, about 2 minutes on one CPU
    python -m fundamentals.flow_matching.demo --stage 4    # one stage

The numbers come from the functions of experiments.py, with the same seeds.
So they equal the numbers in figures/flow_matching_results.json.
"""

import argparse

import numpy as np

from . import experiments as ex
from . import paths


def stage_1(data):
    rng = np.random.default_rng(11)
    x0, x1 = rng.standard_normal(2), data[0]
    print("Stage 1  one line from the noise point", x0.round(2), "to the data point", x1.round(2))
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = paths.interpolate(x0, x1, t)
        print(f"         t = {t:4.2f}  point {x.round(3)}  velocity {paths.conditional_velocity(x0, x1, t).round(3)}")
    r = ex.e7_time_density()
    print(f"         pi0 training times: {100 * r['share_below_0.5']:.1f} % below 0.5, "
          f"{100 * r['share_above_0.9']:.1f} % above 0.9, largest {r['largest_sample']:.4f}")


def stage_2(data):
    r, _ = ex.e1_lines_and_field(data)
    print(f"Stage 2  {r['pairs_of_trajectories']} pairs of trajectories from 240 start points")
    print(f"         drawn curves that cross: training lines {r['crossing_pairs_training_lines']}, "
          f"field trajectories {r['crossing_pairs_field_trajectories']}")
    print(f"         same place at the same time, until t = 0.99: training lines "
          f"{r['same_time_crossings_until_t_0.99_training_lines']}, "
          f"field trajectories {r['same_time_crossings_until_t_0.99_field_trajectories']}")
    print(f"         detour of a field trajectory (length / straight distance): mean {r['detour_field_mean']:.3f}, "
          f"largest {r['detour_field_max']:.2f}")
    print(f"         at the point {r['probe_point']} and t = {r['probe_time']}: average velocity "
          f"{np.round(r['probe_average_velocity'], 3)}, spread of the line velocities {r['probe_spread_of_line_velocities']:.2f}")


def stage_3(data, steps):
    r, _ = ex.e3_training(data, steps)
    lc, lm, s = r["loss_conditional"], r["loss_marginal"], r["samples"]
    print(f"Stage 3  network with {r['weights']} weights, {r['training_steps']} steps, {r['seconds']:.0f} s")
    print(f"         training loss: first 100 steps {r['loss_first_100_steps']:.3f}, last 100 steps {r['loss_last_100_steps']:.3f}")
    print("         field        loss against the single line   loss against the average velocity")
    for key in ("zero_field", "network", "exact_field"):
        print(f"         {key:12s} {lc[key]:8.3f}                       {lm[key]:8.4f}")
    print("         sampler                     median distance to a training point   on a training point")
    for key in ("network_10_steps", "network_50_steps", "exact_field_200_steps", "new_data"):
        print(f"         {key:27s} {s[key]['median_distance_to_training_point']:8.4f}"
              f"                              {100 * s[key]['share_on_a_training_point']:5.1f} %")


def stage_4(data):
    r, _ = ex.e2_step_count(data)
    print("Stage 4  Euler steps   mean distance to center   within 3 sd   on a training point   energy distance")
    for row in r["rows"]:
        print(f"         {row['steps']:6d}        {row['mean_distance_to_center']:8.4f}              "
              f"{100 * row['share_within_3_sd']:5.1f} %       {100 * row['share_on_a_training_point']:5.1f} %"
              f"             {row['energy_distance']:.4f}")
    print(f"         the data itself: mean distance to center {r['data_mean_distance_to_center']:.4f} "
          f"(theory {r['theory_mean_distance_to_center']:.4f}), energy distance {r['reference_energy_distance']:.4f}")
    print(f"         one step: largest distance to the data mean {r['one_step_max_distance_to_data_mean']:.1e}")
    print(f"         order of the Euler error: {-r['euler_error_order']:.2f}")


def stage_5(_data):
    r = ex.e4_targets()
    print(f"Stage 5  a prediction error with standard deviation {r['error_sd_of_the_prediction']}, 10 Euler steps")
    print("         the network predicts   mean shift of the sample")
    for key, row in r["sampling_with_a_noisy_predictor"].items():
        print(f"         {key:10s}             {row['mean_shift_of_the_sample']:.4f}")
    print(f"         largest factor: end point {r['largest_factor_end_point']:.0f} (at t = 0.9), "
          f"noise {r['noise_form_first_step_factor']:.0f} (first step at t = {r['noise_form_first_step_time']})")


def stage_6(_data):
    r, _ = ex.e5_guidance()
    print("Stage 6  w     in the wanted clusters   shares of the three clusters   mean radius")
    for row in r["classifier_free"]:
        print(f"         {row['w']:3.1f}   {100 * row['share_in_wanted_clusters']:5.1f} %"
              f"                  {np.round(row['shares_of_the_three_clusters'], 2)}            {row['mean_radius']:.3f}")
    print("         strength   steps   inside the forbidden disc   within 3 sd of a cluster   largest coordinate")
    for row in r["constraint"]:
        print(f"         {row['strength']:6.0f}     {row['steps']:3d}     {100 * row['share_inside_forbidden_disc']:6.2f} %"
              f"                   {100 * row['share_within_3_sd_of_a_cluster']:5.1f} %"
              f"                     {row['largest_coordinate']:.2f}")
    print(f"         samples that end in the disc: {100 * r['share_predicting_the_collision_at_t_0.1']:.0f} % predict it "
          f"at t = 0.1; half of them predict it at t = {r['time_when_half_of_the_colliding_samples_predict_the_collision']}")


def stage_7(_data):
    r, _ = ex.e6_action_chunk()
    k = ex.e8_kv_cache()
    print(f"Stage 7  chunk of {r['waypoints']} waypoints: diffusion {r['network_calls']['diffusion']} calls, "
          f"detour {r['detour_diffusion_mean']:.1f}; flow matching {r['network_calls']['flow_matching']} calls, "
          f"detour {r['detour_flow_matching_mean']:.3f}")
    print(f"         largest error of the result: diffusion {r['final_error_diffusion']:.1e}, "
          f"flow matching {r['final_error_flow_matching']:.1e}, flow matching with one step "
          f"{r['final_error_flow_matching_one_step']:.1e}")
    print(f"         cache of the observation: largest difference {k['largest_difference_block_mask']:.1e} with the "
          f"block mask, {k['largest_difference_full_mask']:.2f} with a full mask")
    print(f"         attention pairs for {k['integration_steps']} steps: {k['pairs_all_tokens_again']} without the cache, "
          f"{k['pairs_with_cache']} with the cache")


STAGES = {1: stage_1, 2: stage_2, 3: stage_3, 4: stage_4, 5: stage_5, 6: stage_6, 7: stage_7}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", type=int, choices=sorted(STAGES), help="print one stage only")
    parser.add_argument("--train-steps", type=int, default=6000, help="training steps of stage 3")
    args = parser.parse_args()
    data = ex.make_data()
    for number in ([args.stage] if args.stage else sorted(STAGES)):
        if number == 3:
            stage_3(data, args.train_steps)
        else:
            STAGES[number](data)


if __name__ == "__main__":
    main()
