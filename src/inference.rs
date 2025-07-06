use burn::{module::Module, prelude::Backend, record::{FullPrecisionSettings, NamedMpkFileRecorder, Recorder}};

use crate::{agent::AlphaZero, connect4::Connect4, tree::MCTree, validation::{play_one_game, Player}};

pub fn play_against_model<B: Backend>(model_path: &String) {
    let opponent = match model_path.as_str() {
        "Human" => Player::Human,
        "MiniMax" => Player::MiniMax(1),
        "Random" => Player::Random,
        _ => {
            let record = NamedMpkFileRecorder::<FullPrecisionSettings>::new()
                .load(model_path.into(), &B::Device::default())
                .expect("Should be able to load the model weights from the provided file");

            let model = AlphaZero::<B>::new().load_record(record);

            let mut exploration_tree = MCTree::init(&model, Connect4::new(), false);
            let improved_policy = exploration_tree.monte_carlo_tree_search(&model);

            println!("MCTS complete. Launching visualizer...");
            if let Err(e) = exploration_tree.visualize() {
                eprintln!("Failed to run viewer: {}", e);
            }
            println!("Viewer closed.");
            println!("Improved policy: {improved_policy:?}");

            Player::MctsModel(model)
        }
    };
    
    println!("==== Game starts ====");
    let human_player = Player::Human;

    let human_start = false;
    let result = if human_start {
        play_one_game(&human_player, &opponent, 6)
    } else {
        -play_one_game(&opponent, &human_player, 6)
    };

    if result > 0.0 {
        println!("Human Win!");
    } else if result == 0.0 {
        println!("Draw!");
    } else {
        println!("Opponent Win!");
    }
}