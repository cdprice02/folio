//! How `greedy` and `sample` extend a prompt, apart from matching Python (see `parity.rs`).

mod common;

use common::{TestResult, model};
use puck::Error;
use puck::generate::{Rng, greedy, sample, stream};

#[test]
fn the_result_starts_with_the_prompt_and_adds_count_tokens() -> TestResult {
    let model = model()?;
    let prompt = [2, 3, 4];
    let out = greedy(&model, &prompt, 5)?;
    assert_eq!(out.len(), prompt.len() + 5);
    assert_eq!(out[..3], prompt);
    assert!(out.iter().all(|&id| id < model.config().vocab_size));
    Ok(())
}

#[test]
fn a_count_of_zero_returns_the_prompt() -> TestResult {
    let model = model()?;
    assert_eq!(greedy(&model, &[2, 3], 0)?, [2, 3]);
    Ok(())
}

#[test]
fn a_prompt_longer_than_the_context_is_cropped_not_rejected() -> TestResult {
    let model = model()?;
    let prompt = vec![1; model.config().context_length + 4];
    let out = greedy(&model, &prompt, 2)?;
    assert_eq!(out.len(), prompt.len() + 2);
    assert_eq!(out[..prompt.len()], prompt[..]);
    Ok(())
}

#[test]
fn each_token_depends_only_on_the_window_before_it() -> TestResult {
    // Two calls of 3 tokens must equal one call of 6, because the second call's
    // prompt is the first call's output.
    let model = model()?;
    let once = greedy(&model, &[2, 3], 6)?;
    let twice = greedy(&model, &greedy(&model, &[2, 3], 3)?, 3)?;
    assert_eq!(once, twice);
    Ok(())
}

#[test]
fn an_empty_prompt_is_reported() -> TestResult {
    let model = model()?;
    assert!(matches!(greedy(&model, &[], 3), Err(Error::EmptyPrompt)));
    Ok(())
}

#[test]
fn an_id_outside_the_vocabulary_is_reported() -> TestResult {
    let model = model()?;
    let bad = model.config().vocab_size;
    assert!(matches!(greedy(&model, &[bad], 1), Err(Error::UnknownId(id)) if id == bad));
    Ok(())
}

#[test]
fn a_temperature_of_zero_is_greedy() -> TestResult {
    let model = model()?;
    let mut rng = Rng::new(0);
    assert_eq!(
        sample(&model, &[2, 3], 6, 0.0, &[], &mut rng)?,
        greedy(&model, &[2, 3], 6)?
    );
    Ok(())
}

#[test]
fn the_same_seed_gives_the_same_tokens_and_another_seed_a_different_run() -> TestResult {
    let model = model()?;
    let run = |seed| sample(&model, &[2, 3], 40, 1.0, &[], &mut Rng::new(seed));
    assert_eq!(run(7)?, run(7)?);
    assert!((0..8).any(|seed| run(seed).ok() != run(7).ok()));
    assert!(run(7)?.iter().all(|&id| id < model.config().vocab_size));
    Ok(())
}

#[test]
fn a_very_low_temperature_picks_the_likeliest_token() -> TestResult {
    let model = model()?;
    let low = sample(&model, &[2, 3], 6, 1e-4, &[], &mut Rng::new(3))?;
    assert_eq!(low, greedy(&model, &[2, 3], 6)?);
    Ok(())
}

#[test]
fn a_stop_ends_the_reply_and_is_left_out() -> TestResult {
    let model = model()?;
    let greedy_run = greedy(&model, &[2, 3], 8)?;
    // The 3rd to 5th new tokens as a stop: the reply is the 2 before them.
    let stop = &greedy_run[4..7];
    let reply = sample(&model, &[2, 3], 8, 0.0, stop, &mut Rng::new(0))?;
    assert_eq!(reply, greedy_run[..4]);
    Ok(())
}

#[test]
fn a_stop_that_reaches_into_the_prompt_does_not_count() -> TestResult {
    let model = model()?;
    let first = greedy(&model, &[2, 3], 1)?[2];
    // The prompt ends with 3, and the stop is that token and the first new one.
    let reply = sample(&model, &[2, 3], 4, 0.0, &[3, first], &mut Rng::new(0))?;
    assert_eq!(reply, greedy(&model, &[2, 3], 4)?);
    Ok(())
}

#[test]
fn the_count_limits_a_reply_that_never_stops() -> TestResult {
    let model = model()?;
    let stop = [model.config().vocab_size - 1; 12];
    let reply = sample(&model, &[2, 3], 5, 1.0, &stop, &mut Rng::new(1))?;
    assert_eq!(reply.len(), 7);
    Ok(())
}

#[test]
fn a_bad_temperature_is_reported() -> TestResult {
    let model = model()?;
    for bad in [-0.5, f32::NAN, f32::INFINITY] {
        let result = sample(&model, &[2], 1, bad, &[], &mut Rng::new(0));
        assert!(matches!(result, Err(Error::InvalidTemperature(_))));
    }
    Ok(())
}

#[test]
fn sampling_reports_an_empty_prompt_and_allows_a_count_of_zero() -> TestResult {
    let model = model()?;
    let mut rng = Rng::new(0);
    assert!(matches!(
        sample(&model, &[], 3, 1.0, &[], &mut rng),
        Err(Error::EmptyPrompt)
    ));
    assert_eq!(sample(&model, &[2], 0, 1.0, &[], &mut rng)?, [2]);
    Ok(())
}

#[test]
fn random_numbers_are_in_the_unit_interval_and_follow_the_seed() {
    let mut a = Rng::new(42);
    let mut b = Rng::new(42);
    let draws: Vec<f64> = (0..1000).map(|_| a.next_unit()).collect();
    assert!(draws.iter().all(|&x| (0.0..1.0).contains(&x)));
    assert!(
        draws
            .iter()
            .all(|&x| (x - b.next_unit()).abs() < f64::EPSILON)
    );

    let mean = draws.iter().sum::<f64>() / 1000.0;
    assert!((mean - 0.5).abs() < 0.05, "mean {mean}");
}

#[test]
fn a_stream_emits_the_tokens_sample_returns() -> TestResult {
    let model = model()?;
    let greedy_run = greedy(&model, &[2, 3], 8)?;
    // With and without a stop that holds tokens back, emission order is the reply.
    for stop in [
        &[][..],
        &greedy_run[6..9.min(greedy_run.len())],
        &greedy_run[5..7],
    ] {
        let mut emitted = Vec::new();
        stream(&model, &[2, 3], 8, 0.0, stop, &mut Rng::new(0), &mut |id| {
            emitted.push(id);
            Ok(())
        })?;
        let reply = sample(&model, &[2, 3], 8, 0.0, stop, &mut Rng::new(0))?;
        assert_eq!(reply[..2], [2, 3]);
        assert_eq!(emitted, reply[2..]);
    }
    Ok(())
}

#[test]
fn a_stream_stops_at_the_first_error_from_the_callback() -> TestResult {
    let model = model()?;
    let mut calls = 0;
    let result = stream(&model, &[2], 8, 1.0, &[], &mut Rng::new(0), &mut |_| {
        calls += 1;
        Err(Error::NoLogits)
    });
    assert!(matches!(result, Err(Error::NoLogits)));
    assert_eq!(calls, 1);
    Ok(())
}
