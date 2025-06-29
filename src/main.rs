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
mod parameters;


use std::env;

use burn::prelude::*;
use burn::{backend::{Autodiff, Cuda}, prelude::Backend, record::{FullPrecisionSettings, NamedMpkFileRecorder, Recorder}};
use rayon::ThreadPoolBuilder;
use crate::parameters::NUM_THREADS;
use crate::{agent::AlphaZero, inference::play_against_model, training::train};

fn main() {
    /*let players = [
        Player::Random,
        Player::Greedy,
        Player::Model(load_model("artifacts/models/model_iteration_0.mpk")),
        Player::Model(load_model("artifacts/models/model_iteration_8.mpk")),
        Player::Model(load_model("artifacts/models/model_iteration_26.mpk")),
        Player::Model(load_model("artifacts/models/model_iteration_45.mpk")),
        Player::Model(load_model("artifacts/models/model_iteration_54.mpk")),
        Player::Model(load_model("artifacts/models/model_iteration_68.mpk")),
        Player::Model(load_model("artifacts/models/best_model.mpk")),
        Player::Model(load_model("artifacts/models/model_iteration_82_best.mpk")),
    ];

    compute_elo_rankings::<Cuda, 10>(players);
    assert!(0 == 1);*/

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