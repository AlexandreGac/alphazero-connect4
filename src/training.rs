use std::{time::Instant, vec};

use burn::{module::{AutodiffModule, Module}, optim::{AdamConfig, GradientsParams, Optimizer}, prelude::Backend, record::{FullPrecisionSettings, NamedMpkFileRecorder}, tensor::{backend::AutodiffBackend, cast::ToElement, Tensor}};
use crossbeam_channel::Sender;
use rand::prelude::*;
use rayon::prelude::*;
use rand::distr::weighted::WeightedIndex;

use crate::{agent::AlphaZero, connect4::Connect4, parameters::{BATCH_SIZE, LEARNING_RATE, NUM_EPISODES, NUM_ITERATIONS, SEED}, tree::MCTree, validation::{evaluate_model, validate_model}};

struct EpisodeStep {
    state: Connect4,
    improved_policy: [f32; 7],
    final_value: f32
}

pub struct InferenceRequest<B: Backend> {
    pub state: Tensor<B, 4>,
    pub response_sender: Sender<InferenceResult>,
}

pub struct InferenceResult {
    pub policy: [f32; 7],
    pub value: f32,
}

pub fn train<B: AutodiffBackend>() {
    B::seed(SEED);
    let mut rng = rand::rng();
    let mut model = AlphaZero::<B>::new();
    let mut optimizer = AdamConfig::new().init();
    let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::new();

    println!("Device: {:?}\n", B::Device::default());

    let mut episode_steps = vec![];
    
    for iteration in 0..NUM_ITERATIONS {
        println!("ITERATION {iteration}");

        let start = Instant::now();
        for _episode in 0..NUM_EPISODES {
            //println!("Episode {episode}");
            let mut search_tree = MCTree::init(&model.valid(), Connect4::new());
            let mut history = run_game_episode(&model.valid(), &mut search_tree);
            episode_steps.append(&mut history);
        }
        //let mut result = run_parallel_episodes(&model.valid());
        //episode_steps.append(&mut result);
        let end = Instant::now();
        println!("Self-play finished in {:?}", end - start);

        episode_steps.shuffle(&mut rng);

        println!("Minibatch SGD started\n");
        let mut new_model = model.clone();
        for (_batch_number, batch) in episode_steps.chunks(BATCH_SIZE).enumerate() {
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
            let gradients = compute_gradients(
                predicted_policy_tensor, target_policy_tensor,
                predicted_value_tensor, target_value_tensor
            );

            let grads = GradientsParams::from_grads(gradients, &new_model);
            new_model = optimizer.step(LEARNING_RATE, new_model, grads);
        }

        if validate_model(model.valid(), new_model.valid()) {
            model = new_model;
            episode_steps.clear();
            let file_path = format!("artifacts/models/model_iteration_{}.mpk", iteration);
            model.clone().save_file(file_path, &recorder).expect("Unable to save model!");

            println!("");
            evaluate_model(model.valid());
        }

        println!("");
    }
}

fn run_game_episode<B: Backend>(model: &AlphaZero<B>, mut search_tree: &mut MCTree) -> Vec<EpisodeStep> {
    let mut rng = rand::rng();
    let mut game = Connect4::new();
    let mut history = vec![];

    let result = loop {
        let improved_policy = search_tree.monte_carlo_tree_search(model);
        let turn = game.get_turn();

        history.push(EpisodeStep {
            state: game.clone(),
            improved_policy,
            final_value: turn
        });

        // Encourages exploration on first moves and exploitation on final moves
        let action_index = if game.get_total_moves() >= 10 {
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
            Ok("Game in progress") => search_tree = search_tree.traverse(action_index),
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

fn compute_gradients<B: AutodiffBackend>(
    predicted_policy: Tensor<B, 2>, target_policy: Tensor<B, 2>,
    predicted_value: Tensor<B, 1>, target_value: Tensor<B, 1>
) -> B::Gradients {
    let difference = predicted_value - target_value.detach();
    let policy_loss = -(target_policy.detach() * predicted_policy.log()).sum_dim(1).mean();
    let value_loss = (difference.clone() * difference).mean();
    let loss = policy_loss + value_loss;

    let gradients = loss.backward();
    gradients
}

fn run_episode<B: Backend>(mut search_tree: MCTree, sender: &Sender<InferenceRequest<B>>) -> Vec<EpisodeStep> {
    let mut rng = rand::rng();
    let mut game = Connect4::new();
    let mut history = vec![];

    let result = loop {
        let improved_policy = search_tree.parallel_monte_carlo_tree_search(sender);
        let turn = game.get_turn();

        history.push(EpisodeStep {
            state: game.clone(),
            improved_policy,
            final_value: turn
        });

        // Encourages exploration on first moves and exploitation on final moves
        let action_index = if game.get_total_moves() >= 10 {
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
            Ok("Game in progress") => search_tree = search_tree.traverse_new(action_index),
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
    let (sender, receiver) = crossbeam_channel::unbounded::<InferenceRequest<B>>();
    
    let game = Connect4::new();
    let (policy_tensor, _value_tensor) = model.forward(game.to_tensor());
    let policy = policy_tensor.into_data()
        .into_vec()
        .unwrap()
        .try_into()
        .unwrap();

    let handle = std::thread::spawn(move || {
        let episodes = (0..NUM_EPISODES).into_par_iter().flat_map(|_episode| {
            let search_tree = MCTree::new(policy, &game);
            let history = run_episode(search_tree, &sender);
            history
        }).collect::<Vec<_>>();

        episodes
    });

    let mut requests_batch = vec![];
    while let Ok(request) = receiver.recv() {
        requests_batch.push(request);
        if receiver.is_empty() {
            //println!("Computing a batch of size {}", requests_batch.len());
            let states_to_infer = requests_batch.iter()
                .map(|req| req.state.clone())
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

            for (i, response_sender) in response_senders.into_iter().enumerate() {
                let response = InferenceResult {
                    policy: policies[i],
                    value: values[i],
                };
                response_sender.send(response).expect("An error occured!");
            }
        }
    }

    let episodes_steps = handle.join().expect("Computation failed!");
    episodes_steps
}