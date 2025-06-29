use std::{collections::{HashMap, VecDeque}, sync::{Arc, RwLock}, thread, time::Instant, vec};

use burn::{module::{AutodiffModule, Module}, optim::{decay::WeightDecayConfig, AdamConfig, GradientsParams, Optimizer}, prelude::Backend, record::{FullPrecisionSettings, NamedMpkFileRecorder}, tensor::{backend::AutodiffBackend, cast::ToElement, Tensor}};
use crossbeam_channel::Sender;
use rand::prelude::*;
use rayon::prelude::*;
use rand::distr::weighted::WeightedIndex;

use crate::{agent::AlphaZero, connect4::Connect4, load_model, logger::{MetricUpdate, TuiLogger}, parameters::{BATCH_SIZE, LEARNING_RATE, NUM_EPISODES, NUM_ITERATIONS, REPLAY_BUFFER_SIZE, SEED, WEIGHT_DECAY}, tree::MCTree, validation::{evaluate_model_parallel, validate_model_parallel, Player}};

struct EpisodeStep {
    state: Connect4,
    improved_policy: [f32; 7],
    final_value: f32
}

#[derive(Clone, Copy, Debug)]
pub struct CacheEntry {
    pub policy: [f32; 7],
    pub value: f32,
}

pub struct InferenceRequest {
    pub state: Connect4,
    pub response_sender: Sender<InferenceResult>,
}

pub struct InferenceResult {
    pub policy: [f32; 7],
    pub value: f32,
}

pub type PriorsCache = Arc<RwLock<HashMap<[[i32; 6]; 7], CacheEntry>>>;

pub fn train<B: AutodiffBackend>() {
    B::seed(SEED);
    let mut rng = rand::rng();
    let logger = TuiLogger::new();

    let mut model = AlphaZero::<B>::new();
    let evaluator = load_model::<B>("artifacts/models/best_model.mpk");
    let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::new();
    let mut optimizer = AdamConfig::new()
        .with_weight_decay(Some(WeightDecayConfig::new(WEIGHT_DECAY)))
        .init();

    logger.log(MetricUpdate::GeneralLog(format!("Device: {:?}", B::Device::default())));

    let mut episode_steps = VecDeque::with_capacity(REPLAY_BUFFER_SIZE);
    
    for iteration in 0..NUM_ITERATIONS {
        logger.log(MetricUpdate::IterationStart { iteration });

        let start = Instant::now();
        let results = run_parallel_episodes(&model.valid());
        for step in results {
            if episode_steps.len() == REPLAY_BUFFER_SIZE {
                episode_steps.pop_front();
                episode_steps.push_back(step);
            }
            else {
                episode_steps.push_back(step);
            }
        }
        logger.log(MetricUpdate::SelfPlayFinished {
            duration: start.elapsed(),
            replay_buffer_size: episode_steps.len(),
            avg_game_len: 0.0,
        });

        let training_steps = episode_steps.make_contiguous();
        training_steps.shuffle(&mut rng);

        let start = Instant::now();
        let mut new_model = model.clone();

        let num_batches = (training_steps.len() as f32 / BATCH_SIZE as f32).ceil() as u32;
        let mut total_policy_loss = 0.0;
        let mut total_value_loss = 0.0;

        for (_batch_number, batch) in training_steps.chunks(BATCH_SIZE).enumerate() {
            let states = batch.iter().map(|e|
                e.state.to_tensor::<B>()
            ).collect::<Vec<_>>();

            let target_policies = batch.iter()
                .map(|e| Tensor::<B, 1>::from_floats(e.improved_policy, &B::Device::default()))
                .map(|tensor| tensor.unsqueeze::<2>())
                .collect::<Vec<_>>();

            let target_values = batch.iter()
                .map(|e| e.final_value)
                .collect::<Vec<_>>();

            let state_tensor = Tensor::cat(states, 0);
            let target_policy_tensor = Tensor::cat(target_policies, 0);
            let target_value_tensor = Tensor::<B, 1>::from_floats(
                target_values.as_slice(), 
                &B::Device::default()
            );

            let (predicted_policy_tensor, predicted_value_tensor) = new_model.forward(state_tensor);
            let (policy_loss, value_loss, gradients) = compute_gradients(
                predicted_policy_tensor, target_policy_tensor,
                predicted_value_tensor, target_value_tensor
            );

            let grads = GradientsParams::from_grads(gradients, &new_model);
            new_model = optimizer.step(LEARNING_RATE, new_model, grads);

            total_policy_loss += policy_loss;
            total_value_loss += value_loss;
        }

        logger.log(MetricUpdate::TrainingFinished {
            duration: start.elapsed(),
            avg_policy_loss: total_policy_loss / num_batches as f32,
            avg_value_loss: total_value_loss / num_batches as f32,
        });

        let start = Instant::now();
        let is_better = validate_model_parallel(model.valid(), new_model.valid());

        logger.log(MetricUpdate::ValidationFinished {
            duration: start.elapsed(),
            win_rate: 0.0,
            elo_diff: 0.0,
        });

        if is_better {
            model = new_model;
            let file_path = format!("artifacts/models/model_iteration_{}.mpk", iteration);
            model.clone().save_file(file_path, &recorder).expect("Unable to save model!");

            let start = Instant::now();
            evaluate_model_parallel(&Player::Model(model.valid()), &Player::Model(evaluator.valid()));
            logger.log(MetricUpdate::GeneralLog(format!("Parallel evaluation finished in {:?}\n", start.elapsed())));
        }
    }

    logger.stop();
}

fn compute_gradients<B: AutodiffBackend>(
    predicted_policy: Tensor<B, 2>, target_policy: Tensor<B, 2>,
    predicted_value: Tensor<B, 1>, target_value: Tensor<B, 1>
) -> (f32, f32, B::Gradients) {
    let difference = predicted_value - target_value.detach();
    let policy_loss = -(target_policy.detach() * predicted_policy.log()).sum_dim(1).mean();
    let value_loss = (difference.clone() * difference).mean();
    let loss = policy_loss.clone() + value_loss.clone();

    let policy_loss_val = policy_loss.into_scalar().to_f32();
    let value_loss_val = value_loss.into_scalar().to_f32();

    let gradients = loss.backward();
    (policy_loss_val, value_loss_val, gradients)
}

fn run_episode(mut search_tree: MCTree, sender: &Sender<InferenceRequest>, cache: &PriorsCache) -> Vec<EpisodeStep> {
    let mut rng = rand::rng();
    let mut game = Connect4::new();
    let mut history = vec![];

    let result = loop {
        let improved_policy = search_tree.parallel_monte_carlo_tree_search(sender, cache);
        let turn = game.get_turn();

        history.push(EpisodeStep {
            state: game.clone(),
            improved_policy,
            final_value: turn
        });

        // Encourages exploration on first moves and exploitation on final moves
        let action_index = if game.get_total_moves() >= 12 {
            improved_policy
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                .map(|(index, _)| index)
                .unwrap()
        }
        else {
            let distribution = WeightedIndex::new(&improved_policy).unwrap();
            distribution.sample(&mut rng)
        };

        match game.play(action_index) {
            Ok("Game in progress") => search_tree = search_tree.traverse_new(action_index, true),
            Ok("Draw") => break 0.0,
            Ok(_) => break turn,
            Err(_) => panic!("The model played an illegal move!")
        }
    };

    for episode_step in &mut history {
        episode_step.final_value *= result;
    }

    history
}


fn run_parallel_episodes<B: Backend>(model: &AlphaZero<B>) -> Vec<EpisodeStep> {
    let (sender, receiver) = crossbeam_channel::unbounded::<InferenceRequest>();
    let cache: PriorsCache = Arc::new(RwLock::new(HashMap::new()));
    
    let game = Connect4::new();
    let (policy_tensor, _value_tensor) = model.forward(game.to_tensor());
    let policy = policy_tensor.into_data()
        .into_vec()
        .unwrap()
        .try_into()
        .unwrap();

    let thread_cache: PriorsCache = Arc::clone(&cache);
    let handle = thread::spawn(move || {
        let episodes = (0..NUM_EPISODES).into_par_iter().flat_map(|_episode| {
            let search_tree = MCTree::new(policy, &game, true);
            let history = run_episode(search_tree, &sender, &thread_cache);
            history
        }).collect::<Vec<_>>();

        episodes
    });

    let mut requests_batch = vec![];
    while let Ok(request) = receiver.recv() {
        requests_batch.push(request);
        if receiver.is_empty() {
            process_parallel_batch(&mut requests_batch, model, &cache);
        }
    }

    let episodes_steps = handle.join().expect("Computation failed!");
    episodes_steps
}

pub fn process_parallel_batch<B: Backend>(requests_batch: &mut Vec<InferenceRequest>, model: &AlphaZero<B>, cache: &PriorsCache) {
    let states_to_infer = requests_batch.iter()
        .map(|req| req.state.to_tensor())
        .collect::<Vec<_>>();

    let raw_states = requests_batch.iter()
        .map(|req| req.state.get_state())
        .collect::<Vec<_>>();
    
    let response_senders = requests_batch.drain(..)
        .map(|req| req.response_sender)
        .collect::<Vec<_>>();

    let state_tensor = Tensor::cat(states_to_infer, 0);
    let (policy_tensor, value_tensor) = model.forward(state_tensor);

    let policies = policy_tensor.iter_dim(0).map(|p| {
        p.into_data()
            .into_vec()
            .unwrap()
            .try_into()
            .unwrap()
    }).collect::<Vec<[f32; 7]>>();

    let values = value_tensor.iter_dim(0).map(|v| {
        v.into_scalar().to_f32()
    }).collect::<Vec<f32>>();

    let mut cache_writer = cache.write().unwrap();

    for (i, response_sender) in response_senders.into_iter().enumerate() {
        cache_writer.insert(raw_states[i], CacheEntry { policy: policies[i], value: values[i] });
        let response = InferenceResult {
            policy: policies[i],
            value: values[i],
        };
        response_sender.send(response).expect("An error occured!");
    }
}