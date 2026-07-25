import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.linear_model import LinearRegression, Ridge, Lasso, Perceptron
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

# --- Page Config ---
st.set_page_config(
    page_title="Housing Price Dashboard & Multi-Variate Predictor",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 Housing Price Benchmark & Multi-Variate Prediction System")
st.markdown("Evaluate machine learning pipelines or predict house prices using all spatial, physical, and engineered architectural variables.")

# --- Helper: Dynamic Feature Engineering ---
def engineer_features(df_in):
    df_out = df_in.copy()
    df_out['Built_to_Site_Ratio'] = df_out['Built_Area_sqm'] / (df_out['Site_Area_sqm'] + 1e-5)
    df_out['Area_Per_Room'] = df_out['Built_Area_sqm'] / (df_out['Number_of_Rooms'] + 1e-5)
    return df_out

# --- Load Data & Compute Benchmark Results ---
@st.cache_data
def load_data_and_benchmark():
    raw_df = pd.read_csv('houses_improved.csv')
    
    # Feature Engineering
    df = engineer_features(raw_df)
    
    X = df.drop(columns=['Price_ETB'])
    y = df['Price_ETB']

    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

    models = {
        'LinearRegression': LinearRegression(),
        'Ridge': Ridge(alpha=1.0),
        'Lasso': Lasso(alpha=1.0),
        'SVR': SVR(kernel='rbf', C=1.0, epsilon=0.1),
        'Perceptron': Perceptron(max_iter=1000, random_state=42),
        'GBM (Tuned)': GradientBoostingRegressor(
            n_estimators=300, 
            learning_rate=0.05, 
            max_depth=5, 
            subsample=0.8, 
            random_state=42
        ),
        'RandomForest': RandomForestRegressor(
            n_estimators=300, 
            max_depth=15, 
            min_samples_split=3, 
            random_state=42
        )
    }

    encoding_methods = {'LabelEncoder': 'label', 'OneHotEncoder': 'ohe'}
    scaling_methods = {'No Scaling': None, 'StandardScaler': StandardScaler(), 'MinMaxScaler': MinMaxScaler()}

    results = []

    for enc_name, enc_type in encoding_methods.items():
        for scale_name, scaler in scaling_methods.items():
            for model_name, model in models.items():
                
                if enc_type == 'label':
                    X_curr = X.copy()
                    for col in cat_cols:
                        le = LabelEncoder()
                        X_curr[col] = le.fit_transform(X_curr[col].astype(str))
                    
                    X_train, X_test, y_train, y_test = train_test_split(X_curr, y, test_size=0.2, random_state=42)
                    
                    if scaler is not None:
                        s_scaler = type(scaler)()
                        X_train = s_scaler.fit_transform(X_train)
                        X_test = s_scaler.transform(X_test)
                        
                    m = type(model)(**model.get_params())
                    m.fit(X_train, y_train)
                    preds = m.predict(X_test)
                    
                elif enc_type == 'ohe':
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                    num_transformer = type(scaler)() if scaler is not None else 'passthrough'
                    
                    preprocessor = ColumnTransformer(
                        transformers=[
                            ('num', num_transformer, num_cols),
                            ('cat', OneHotEncoder(drop=None, handle_unknown='ignore', sparse_output=False), cat_cols)
                        ]
                    )
                    pipe = Pipeline(steps=[('preprocessor', preprocessor), ('model', type(model)(**model.get_params()))])
                    pipe.fit(X_train, y_train)
                    preds = pipe.predict(X_test)
                    
                mae = mean_absolute_error(y_test, preds)
                rmse = np.sqrt(mean_squared_error(y_test, preds))
                r2 = r2_score(y_test, preds)
                
                results.append({
                    'Encoding': enc_name,
                    'Scaling': scale_name,
                    'Model': model_name,
                    'Pipeline Combo': f"{enc_name} + {scale_name}",
                    'MAE (ETB)': round(mae, 2),
                    'RMSE (ETB)': round(rmse, 2),
                    'R² Score': round(r2, 4)
                })

    results_df = pd.DataFrame(results)
    results_sorted = results_df.sort_values(by='R² Score', ascending=False).reset_index(drop=True)
    results_sorted['Full_Label'] = (
        results_sorted['Model']
        + " ("
        + results_sorted['Encoding']
        + " | "
        + results_sorted['Scaling']
        + ")"
    )
    return df, results_df, results_sorted

# --- Train Best Production Model ---
@st.cache_resource
def train_best_model(df):
    X = df.drop(columns=['Price_ETB'])
    y = df['Price_ETB']

    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', 'passthrough', num_cols),
            ('cat', OneHotEncoder(drop=None, handle_unknown='ignore', sparse_output=False), cat_cols)
        ]
    )

    best_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', GradientBoostingRegressor(
            n_estimators=300, 
            learning_rate=0.05, 
            max_depth=5, 
            subsample=0.8, 
            random_state=42
        ))
    ])

    best_pipeline.fit(X, y)
    return best_pipeline, X

df, results_df, results_sorted = load_data_and_benchmark()
best_pipeline, X_df = train_best_model(df)

# --- Top Key Metrics ---
best_model = results_sorted.iloc[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Top Model", best_model['Model'])
c2.metric("Best Pipeline", f"{best_model['Encoding']} | {best_model['Scaling']}")
c3.metric("Highest R² Score", f"{best_model['R² Score']:.4f}")
c4.metric("MAE (ETB)", f"{best_model['MAE (ETB)']:,.2f}")

st.divider()

# --- Tabs ---
tab_pred, tab_heat, tab_rank, tab_data = st.tabs([
    "🔮 Multi-Variate Price Predictor",
    "📊 Heatmap Analysis", 
    "🏆 Model Rankings", 
    "📋 Benchmark Data"
])

# --- TAB 1: Real-time Multi-Variate Predictor ---
with tab_pred:
    st.header("💡 Calculate Price Prediction using Multi-Variate Variables")
    st.markdown("Adjust physical, spatial, and proximity variables to generate instant price estimates in **ETB**.")

    user_inputs = {}

    st.subheader("1. Property Physical Features")
    col_p1, col_p2, col_p3, col_p4 = st.columns(4)
    user_inputs['Number_of_Rooms'] = col_p1.number_input("Number of Rooms", min_value=1, max_value=20, value=int(df['Number_of_Rooms'].median()), step=1)
    user_inputs['Site_Area_sqm'] = col_p2.number_input("Site Area (sqm)", min_value=10.0, max_value=2000.0, value=float(df['Site_Area_sqm'].median()), step=5.0)
    user_inputs['Built_Area_sqm'] = col_p3.number_input("Built Area (sqm)", min_value=10.0, max_value=2000.0, value=float(df['Built_Area_sqm'].median()), step=5.0)
    user_inputs['Property_Years'] = col_p4.number_input("Property Age (Years)", min_value=0, max_value=100, value=int(df['Property_Years'].median()), step=1)

    st.subheader("2. Typology & Quality Features")
    col_t1, col_t2, col_t3, col_t4 = st.columns(4)
    user_inputs['Construction_Materials'] = col_t1.selectbox("Construction Material", sorted(df['Construction_Materials'].unique()))
    user_inputs['Housing_Typology'] = col_t2.selectbox("Housing Typology", sorted(df['Housing_Typology'].unique()))
    user_inputs['Land_Value_Grading'] = col_t3.selectbox("Land Value Grading", sorted(df['Land_Value_Grading'].unique()))
    user_inputs['Type_of_Nearest_Road'] = col_t4.selectbox("Nearest Road Type", sorted(df['Type_of_Nearest_Road'].unique()))

    st.subheader("3. Proximity & Spatial Distances (km)")
    col_s1, col_s2, col_s3 = st.columns(3)
    user_inputs['Proximity_to_CBD_km'] = col_s1.number_input("Distance to CBD (km)", min_value=0.0, max_value=50.0, value=float(df['Proximity_to_CBD_km'].median()), step=0.1)
    user_inputs['Proximity_to_Bus_Station_km'] = col_s2.number_input("Distance to Bus Station (km)", min_value=0.0, max_value=20.0, value=float(df['Proximity_to_Bus_Station_km'].median()), step=0.1)
    user_inputs['Proximity_to_Schools_km'] = col_s3.number_input("Distance to Schools (km)", min_value=0.0, max_value=20.0, value=float(df['Proximity_to_Schools_km'].median()), step=0.1)

    st.markdown("---")
    if st.button("🚀 Calculate Estimated Price", type="primary", use_container_width=True):
        input_raw = pd.DataFrame([user_inputs])
        input_data = engineer_features(input_raw)
        
        for col in X_df.columns:
            input_data[col] = input_data[col].astype(X_df[col].dtype)

        try:
            predicted_price = best_pipeline.predict(input_data)[0]
            st.success(f"### Estimated Property Value: **{predicted_price:,.2f} ETB**")
            st.info(f"Model used: **{best_model['Model']}** | Benchmark R² Score = **{best_model['R² Score']:.4f}**")
        except Exception as e:
            st.error(f"Error executing prediction: {e}")

# --- TAB 2: Heatmap ---
with tab_heat:
    st.subheader("Performance Heatmap (R² Score)")
    pivot_r2 = results_df.pivot(index='Model', columns='Pipeline Combo', values='R² Score')
    fig_heatmap, ax_hm = plt.subplots(figsize=(10, 5))
    sns.heatmap(pivot_r2, annot=True, fmt=".3f", cmap="magma", cbar_kws={'label': 'R² Score'}, ax=ax_hm)
    plt.title('R² Score Across Pipelines', fontsize=12, fontweight='bold')
    plt.xticks(rotation=25, ha='right')
    st.pyplot(fig_heatmap)

# --- TAB 3: Model Rankings ---
with tab_rank:
    st.subheader("Ranked Performance Bar Chart")
    fig_bar, ax_bar = plt.subplots(figsize=(10, 12))
    sns.barplot(
        data=results_sorted,
        x='R² Score',
        y='Full_Label',
        hue='Full_Label',
        palette='rocket',
        ax=ax_bar
    )
    if ax_bar.legend_:
        ax_bar.legend_.remove()
    plt.xlim(-0.3, 1.0)
    plt.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    plt.grid(axis='x', linestyle=':', alpha=0.6)
    st.pyplot(fig_bar)

# --- TAB 4: Benchmark Data ---
with tab_data:
    st.subheader("Complete Leaderboard")
    st.dataframe(
        results_sorted[['Full_Label', 'Model', 'Encoding', 'Scaling', 'MAE (ETB)', 'RMSE (ETB)', 'R² Score']],
        use_container_width=True
    )