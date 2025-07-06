pub const SEED: u64 = 42;
pub const NUM_RES_BLOCKS: usize = 8;
pub const NUM_FILTERS: usize = 64;

pub const REPLAY_BUFFER_SIZE: usize = 100_000;
pub const MIN_REPLAY_SIZE: usize = 20_000;
pub const NUM_ITERATIONS: usize = 1000;
pub const NUM_EPISODES: usize = 400;
pub const NUM_THREADS: usize = 64;

pub const NUM_TRAIN_STEPS: usize = 40;
pub const BATCH_SIZE: usize = 512;
pub const LEARNING_RATE: f64 = 1e-2;
pub const WEIGHT_DECAY: f32 = 1e-4;

pub const DIRICHLET_ALPHA: f32 = 1.0;
pub const DIRICHLET_EPSILON: f32 = 0.25;

pub const TEMPERATURE_ANNEALING: usize = 24;    // 12 moves each
pub const NUM_SIMULATIONS: usize = 800;
pub const TEMPERATURE: f32 = 1.0;
pub const C_PUCT: f32 = 3.0;

pub const SKIP_VALIDATION: bool = true;
pub const EVALUATION_GAMES: usize = 1000;
pub const WIN_RATE_THRESHOLD: f32 = 0.55;