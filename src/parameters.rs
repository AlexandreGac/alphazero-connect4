pub const SEED: u64 = 42;
pub const NUM_RES_BLOCKS: usize = 3;
pub const NUM_FILTERS: usize = 32;

pub const REPLAY_BUFFER_SIZE: usize = 100_000;
pub const NUM_ITERATIONS: usize = 1000;
pub const NUM_EPISODES: usize = 100;
pub const NUM_THREADS: usize = 100;

pub const BATCH_SIZE: usize = 256;
pub const LEARNING_RATE: f64 = 1e-3;
pub const WEIGHT_DECAY: f32 = 1e-4;

pub const DIRICHLET_ALPHA: f32 = 0.3;
pub const DIRICHLET_EPSILON: f32 = 0.25;

pub const NUM_SIMULATIONS: usize = 32;
pub const TEMPERATURE: f32 = 1.0;
pub const C_PUCT: f32 = 1.41;

pub const EVALUATION_GAMES: usize = 100;
pub const VALIDATION_GAMES: usize = 100;
pub const TOURNAMENT_GAMES: usize = 100;
pub const WIN_RATE_THRESHOLD: f32 = 0.55;