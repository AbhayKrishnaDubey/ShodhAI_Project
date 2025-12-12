import pandas as pd
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import DQN
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import matplotlib.pyplot as plt

# ==========================================
# 1. DATA PREPROCESSING & CLEANING
# ==========================================
class LendingDataProcessor:
    def __init__(self, filepath):
        self.filepath = filepath
        self.scaler = StandardScaler()
        self.encoders = {}
        
    def load_and_clean(self):
        print("Loading data...")
        # Load only necessary columns to save memory, based on your dataset description
        # We need application features (X) and outcome data (y)
        df = pd.read_csv(self.filepath, compression='gzip', low_memory=False)
        
        # 1. Filter for finished loans only
        df = df[df['loan_status'].isin(['Fully Paid', 'Charged Off'])]
        
        # 2. Define Feature Sets
        # LEAKAGE WARNING: These columns allow the model to cheat. They must be removed from observations.
        leakage_cols = [
            'recoveries', 'collection_recovery_fee', 'last_pymnt_d', 
            'last_pymnt_amnt', 'total_pymnt', 'total_pymnt_inv', 
            'total_rec_prncp', 'total_rec_int', 'total_rec_late_fee',
            'debt_settlement_flag'
        ]
        
        # Features valid for the Agent to see (Available at time of application)
        # Based on your provided 'acc_df.head().T'
        self.feature_cols = [
            'loan_amnt', 'term', 'int_rate', 'installment', 'grade', 'sub_grade',
            'emp_length', 'home_ownership', 'annual_inc', 'verification_status',
            'dti', 'fico_range_low', 'open_acc', 'pub_rec', 'revol_bal', 
            'revol_util', 'mort_acc'
        ]
        
        # Columns needed to calculate Reward, but HIDDEN from the Agent
        self.financial_cols = ['loan_amnt', 'total_pymnt', 'loan_status']
        
        # Keep only relevant data
        df = df[self.feature_cols + ['total_pymnt', 'loan_status']].copy()
        
        # 3. Handling Missing Values & Formatting
        # Convert term ' 36 months' -> 36
        df['term'] = df['term'].str.extract('(\d+)').astype(float)
        
        # Convert emp_length '< 1 year' -> 0, '10+ years' -> 10
        df['emp_length'] = df['emp_length'].str.extract('(\d+)').astype(float).fillna(0)
        
        # Fill numeric NaNs with median
        num_cols = df[self.feature_cols].select_dtypes(include=[np.number]).columns
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
        
        # Categorical Encoding
        cat_cols = ['grade', 'sub_grade', 'home_ownership', 'verification_status']
        for col in cat_cols:
            df[col] = df[col].fillna('Unknown')
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.encoders[col] = le
            
        print(f"Data Loaded. Shape: {df.shape}")
        return df

    def prepare_gym_data(self, df):
        # Split into Observation (X) and Financials (y_reward)
        X = df[self.feature_cols].values
        
        # Scale the observation data (Critical for Neural Networks)
        X = self.scaler.fit_transform(X)
        
        # Financial data for reward calculation
        # [loan_amnt, total_pymnt, status_is_paid]
        # Map Status: Fully Paid = 1, Charged Off = 0
        status = (df['loan_status'] == 'Fully Paid').astype(int).values
        financials = np.column_stack((
            df['loan_amnt'].values, 
            df['total_pymnt'].values, 
            status
        ))
        
        return X, financials

# ==========================================
# 2. CUSTOM GYM ENVIRONMENT (The Simulator)
# ==========================================
class LendingClubEnv(gym.Env):
    """
    Custom Environment that follows gym interface.
    The agent learns to Approve (1) or Deny (0) loans to maximize portfolio return.
    """
    def __init__(self, X, financials, is_training=True):
        super(LendingClubEnv, self).__init__()
        
        self.X = X.astype(np.float32)
        self.financials = financials.astype(np.float32) # [loan_amt, total_pymnt, status]
        self.n_samples = X.shape[0]
        self.is_training = is_training
        
        # Action Space: 0 = Deny, 1 = Approve
        self.action_space = spaces.Discrete(2)
        
        # Observation Space: The normalized feature vector of the applicant
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(X.shape[1],), dtype=np.float32
        )
        
        # Indexes for separating classes (to handle imbalance)
        self.paid_indices = np.where(self.financials[:, 2] == 1)[0]
        self.default_indices = np.where(self.financials[:, 2] == 0)[0]
        
        self.current_idx = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        if self.is_training:
            # STRATEGY: Balanced Sampling
            # During training, we force the agent to see 50% defaults / 50% paid
            # This prevents the agent from learning "Always Approve" (since 80% pay)
            if np.random.rand() > 0.5:
                self.current_idx = np.random.choice(self.paid_indices)
            else:
                self.current_idx = np.random.choice(self.default_indices)
        else:
            # During testing, we iterate sequentially or randomly naturally
            self.current_idx = np.random.randint(0, self.n_samples)
            
        return self.X[self.current_idx], {}

    def step(self, action):
        # 1. Retrieve financial ground truth
        loan_amt = self.financials[self.current_idx, 0]
        total_pymnt = self.financials[self.current_idx, 1]
        
        reward = 0
        info = {}
        
        # 2. Calculate Reward
        if action == 0: # Deny
            # Opportunity cost is 0. 
            # (Optional: Small penalty -0.01 to encourage activity, but 0 is safer)
            reward = 0 
            info['outcome'] = 'denied'
            
        elif action == 1: # Approve
            # Profit = Total Payment - Principal
            profit = total_pymnt - loan_amt
            
            # SCALING: Neural Networks hate large numbers (e.g. 5000). 
            # We scale the reward by 1/1000. 
            # Profit of $2000 becomes +2.0. Loss of -$5000 becomes -5.0.
            reward = profit / 1000.0
            
            if profit >= 0:
                info['outcome'] = 'approved_paid'
            else:
                info['outcome'] = 'approved_default'

        # 3. Terminate
        # In Contextual Bandits, the episode ends after 1 step.
        terminated = True 
        truncated = False
        
        return self.X[self.current_idx], reward, terminated, truncated, info

# ==========================================
# 3. MAIN EXECUTION PIPELINE
# ==========================================

# --- A. Setup Data ---
# Replace with your actual path
file_path = "accepted_2007_to_2018Q4.csv" 

# NOTE: For this demo to run without the file, I will mock the data structure.
# In production, uncomment the processor lines below.

# processor = LendingDataProcessor(file_path)
# df = processor.load_and_clean()
# X, financials = processor.prepare_gym_data(df)

# --- MOCK DATA GENERATOR (Delete this block when using real file) ---
print("Generating Synthetic Data for demonstration...")
N_SAMPLES = 10000
n_features = 17
X_mock = np.random.randn(N_SAMPLES, n_features).astype(np.float32)
# [Loan Amount, Total Payment, Status (0/1)]
# Mocking logic: 80% pay back 1.1x, 20% default and pay back 0.2x
financials_mock = np.zeros((N_SAMPLES, 3))
for i in range(N_SAMPLES):
    loan_amt = np.random.randint(5000, 30000)
    is_good = 1 if np.random.rand() > 0.2 else 0
    if is_good:
        payment = loan_amt * (1 + np.random.uniform(0.05, 0.20)) # 5-20% interest
    else:
        payment = loan_amt * np.random.uniform(0.0, 0.40) # Recover 0-40%
    financials_mock[i] = [loan_amt, payment, is_good]
    
X, financials = X_mock, financials_mock
# ------------------------------------------------------------------

# --- B. Train/Test Split ---
X_train, X_test, fin_train, fin_test = train_test_split(X, financials, test_size=0.2, random_state=42)

# --- C. Initialize Environments ---
train_env = LendingClubEnv(X_train, fin_train, is_training=True)
test_env = LendingClubEnv(X_test, fin_test, is_training=False)

# --- D. Train Agent (DQN) ---
print("Initializing DQN Agent...")
# We use MlpPolicy because inputs are vectors (not images)
model = DQN(
    "MlpPolicy", 
    train_env, 
    learning_rate=1e-3, 
    buffer_size=50000,
    learning_starts=1000, 
    batch_size=64, 
    gamma=0.50, # Low gamma because future steps don't exist (1-step episode)
    verbose=1,
    exploration_fraction=0.2
)

print("Training Agent...")
model.learn(total_timesteps=50000)
print("Training Complete.")

# ==========================================
# 4. EVALUATION & PORTFOLIO SIMULATION
# ==========================================
print("\n--- Evaluating Portfolio Performance (Test Set) ---")

def evaluate_portfolio(env, model, n_episodes=2000):
    total_profit = 0
    loans_approved = 0
    defaults_approved = 0
    
    # Track returns for histogram
    returns = []
    
    obs, _ = env.reset()
    for _ in range(n_episodes):
        action, _ = model.predict(obs, deterministic=True)
        
        # Manually calculate result to track raw dollar amounts
        obs_next, scaled_reward, done, _, info = env.step(action)
        
        if action == 1:
            # Un-scale reward to get actual Dollar Profit
            actual_profit = scaled_reward * 1000.0
            total_profit += actual_profit
            loans_approved += 1
            returns.append(actual_profit)
            
            if actual_profit < 0:
                defaults_approved += 1
        
        obs = obs_next
        if done:
            obs, _ = env.reset()
            
    return total_profit, loans_approved, defaults_approved, returns

# 1. RL Agent Performance
rl_profit, rl_count, rl_defaults, rl_returns = evaluate_portfolio(test_env, model)

# 2. Baseline: Random Agent
# We create a dummy model that outputs random actions
class RandomModel:
    def predict(self, obs, deterministic=True):
        return np.random.randint(0, 2), None

rand_profit, rand_count, rand_defaults, _ = evaluate_portfolio(test_env, RandomModel())

# 3. Baseline: "Approve All" (Naive Banker)
class ApproveAllModel:
    def predict(self, obs, deterministic=True):
        return 1, None

all_profit, all_count, all_defaults, _ = evaluate_portfolio(test_env, ApproveAllModel())

# --- Report ---
print(f"{'Strategy':<15} | {'Total Profit ($)':<20} | {'Loans Funded':<15} | {'Default Rate':<15}")
print("-" * 75)
print(f"{'RL Agent':<15} | ${rl_profit:,.2f}            | {rl_count:<15} | {(rl_defaults/rl_count if rl_count else 0):.2%}")
print(f"{'Random':<15} | ${rand_profit:,.2f}            | {rand_count:<15} | {(rand_defaults/rand_count if rand_count else 0):.2%}")
print(f"{'Approve All':<15} | ${all_profit:,.2f}            | {all_count:<15} | {(all_defaults/all_count if all_count else 0):.2%}")

# --- Visualization ---
#  
# This helps us see if the RL agent is avoiding the large negative losses (the left tail of the distribution).
plt.figure(figsize=(10, 6))
plt.hist(rl_returns, bins=50, color='blue', alpha=0.7, label='RL Agent Returns')
plt.axvline(0, color='red', linestyle='--')
plt.title("Distribution of Returns on Approved Loans (RL Agent)")
plt.xlabel("Profit/Loss ($)")
plt.ylabel("Frequency")
plt.legend()
plt.show()