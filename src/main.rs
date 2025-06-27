#![recursion_limit = "256"]

mod connect4;
mod tree;
mod agent;
mod viewer;
mod training;
mod validation;
mod inference;
mod parameters;


use std::env;

use burn::backend::{Autodiff, Cuda};
use crate::{inference::play_against_model, training::train};

fn main() {
    let args: Vec<String> = env::args().collect();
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