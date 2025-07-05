#![recursion_limit = "256"]

mod connect4;
mod tree;
mod agent;
mod viewer;
mod training;
mod validation;
mod inference;
mod ratings;
mod logger;
mod memory;
mod parameters;


use std::env;

use burn::prelude::*;
use burn::{backend::{Autodiff, Cuda}, prelude::Backend, record::{FullPrecisionSettings, NamedMpkFileRecorder, Recorder}};
use rayon::ThreadPoolBuilder;
use crate::parameters::NUM_THREADS;
use crate::ratings::compute_elo_rankings;
use crate::validation::Player;
use crate::{agent::AlphaZero, inference::play_against_model, training::train};

fn main() {
    let players = [
        Player::Random,
        Player::MiniMax(1),
        Player::MiniMax(4),
        Player::Model(load_model("artifacts/legacy_4_blocks_64_filters/best_model_1_elo_650.mpk")),
        Player::Model(load_model("artifacts/models/iteration_0_elo_752.mpk")),
        Player::Model(load_model("artifacts/models/iteration_5_elo_870.mpk")),
        Player::Model(load_model("artifacts/models/iteration_12_elo_845.mpk")),
        Player::Model(load_model("artifacts/models/iteration_27_elo_976.mpk")),
        Player::Model(load_model("artifacts/models/iteration_35_elo_1003.mpk")),
        Player::Model(load_model("artifacts/models/iteration_44_elo_897.mpk")),
    ];

    compute_elo_rankings::<Cuda, 10>(players, 0.0, true);
    assert!(0 == 1);

    let args: Vec<String> = env::args().collect();
    ThreadPoolBuilder::new().num_threads(NUM_THREADS).build_global().expect("Unable to build the thread pool!");

    if args.len() == 2 {
        let model_path = &args[1];
        println!("Mode: Play against AI");
        println!("Loading model from: {}", model_path);
        play_against_model::<Cuda>(model_path);
    } else {
        println!("Mode: Training");
        println!("To play against a saved model, run: cargo run --release artifacts/models/model_name.mpk");
        train::<Autodiff<Cuda>>();
    }
}

fn load_model<B: Backend>(model_path: &str) -> AlphaZero<B> {
    let record = NamedMpkFileRecorder::<FullPrecisionSettings>::new()
        .load(model_path.into(), &B::Device::default())
        .expect("Should be able to load the model weights from the provided file");

    let model = AlphaZero::<B>::new().load_record(record);
    model
}