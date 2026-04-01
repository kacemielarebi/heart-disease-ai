import os
import pandas as pd
import numpy as np
import joblib
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display, Image
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sdv.single_table import TVAESynthesizer
from sdv.metadata import SingleTableMetadata

warnings.filterwarnings("ignore")

class HypertensionTrainer:
    def __init__(self):
        os.makedirs("ml_models", exist_ok=True)
        os.makedirs("plots", exist_ok=True)
        self.stage = 0
        self.cv_results_dict = {}
        self.plots_generated = []
        self.label_encoder = None
        self.scaler = RobustScaler()
        self.imputer = SimpleImputer(strategy='median')
        self.pca = None
        self.lda = None

    def classify_bp(self, systolic):
        """
        Classify blood pressure based on systolic pressure only
        (since UCI dataset doesn't have diastolic)
        """
        if pd.isna(systolic):
            return "unknown"
        if systolic >= 180:
            return "hypertensive_crisis"
        if systolic >= 160:
            return "stage2_hypertension"
        if systolic >= 140:
            return "stage1_hypertension"
        if systolic >= 120:
            return "pre_hypertension"
        return "normal"

    def _get_stage_prefix(self):
        return f"{self.stage:02d}_"

    def _display_image(self, filename, title=None):
        """Display image in Jupyter notebook"""
        img_path = os.path.join("plots", filename)
        if os.path.exists(img_path):
            if title:
                print(f"\n{title}")
            display(Image(filename=img_path))
            self.plots_generated.append(filename)

    def plot_correlation_heatmap(self, df, numeric_cols, title, filename):
        plt.figure(figsize=(12, 10))
        sns.heatmap(df[numeric_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", square=True)
        plt.title(title)
        plt.tight_layout()
        full_path = os.path.join("plots", self._get_stage_prefix() + filename)
        plt.savefig(full_path)
        self._display_image(self._get_stage_prefix() + filename, "Correlation Heatmap")
        plt.close()

    def plot_feature_distributions(self, X_before, X_after, feature_names, title_prefix, filename):
        fig, axes = plt.subplots(2, 1, figsize=(10, 8))
        pd.DataFrame(X_before[:, :len(feature_names)], columns=feature_names).boxplot(ax=axes[0], rot=45)
        axes[0].set_title(f"{title_prefix} - Before Scaling")
        pd.DataFrame(X_after[:, :len(feature_names)], columns=feature_names).boxplot(ax=axes[1], rot=45)
        axes[1].set_title(f"{title_prefix} - After Scaling")
        plt.tight_layout()
        full_path = os.path.join("plots", self._get_stage_prefix() + filename)
        plt.savefig(full_path)
        self._display_image(self._get_stage_prefix() + filename, "Scaling Effect")
        plt.close()

    def plot_pca_loadings(self, pca, feature_names, n_components=None, filename="pca_loadings.png"):
        if pca.components_.shape[0] == 0:
            print("Warning: PCA has no components to plot")
            return
        
        if n_components is None:
            n_components = pca.components_.shape[0]
        else:
            n_components = min(n_components, pca.components_.shape[0])
        
        loadings = pca.components_[:n_components, :]
        
        plt.figure(figsize=(max(10, len(feature_names) * 0.4), 
                        max(6, n_components * 0.6)))
        
        sns.heatmap(loadings, annot=True, fmt=".2f", cmap="coolwarm", square=True,
                    xticklabels=feature_names, 
                    yticklabels=[f'PC{i+1}' for i in range(n_components)])
        
        plt.title(f'PCA Loadings (All {n_components} Components)')
        plt.tight_layout()
        
        full_path = os.path.join("plots", self._get_stage_prefix() + filename)
        plt.savefig(full_path)
        self._display_image(self._get_stage_prefix() + filename, "PCA Loadings")
        plt.close()
    
    def plot_lda_scatter(self, X_lda, y, classes, filename, show_centroids=True):
        if X_lda is None or X_lda.shape[1] < 2:
            print(f"Warning: Cannot plot LDA scatter - insufficient dimensions ({X_lda.shape[1] if X_lda is not None else 'None'})")
            return
        plt.figure(figsize=(8, 6))
        for i, cls in enumerate(classes):
            mask = (y == i)
            if np.sum(mask) > 0:
                plt.scatter(X_lda[mask, 0], X_lda[mask, 1], label=cls, alpha=0.6)
        if show_centroids:
            centroids = []
            for i in range(len(classes)):
                mask = (y == i)
                if np.sum(mask) > 0:
                    centroids.append(np.mean(X_lda[mask], axis=0))
            if centroids:
                centroids = np.array(centroids)
                plt.scatter(centroids[:, 0], centroids[:, 1],
                            marker='X', s=200, c='black', edgecolors='white', label='Centroids')
        plt.xlabel('LDA Component 1')
        plt.ylabel('LDA Component 2')
        plt.title('LDA Projection with Centroids' if show_centroids else 'LDA Projection')
        plt.legend()
        plt.tight_layout()
        full_path = os.path.join("plots", self._get_stage_prefix() + filename)
        plt.savefig(full_path)
        self._display_image(self._get_stage_prefix() + filename, "LDA Projection")
        plt.close()

    def plot_feature_importance(self, model, feature_names, filename):
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1]
            plt.figure(figsize=(max(10, len(feature_names) * 0.4), 8))
            plt.bar(range(len(importances)), importances[indices], align='center')
            plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=90, fontsize=8)
            plt.ylabel('Importance')
            plt.title('Feature Importances')
            plt.tight_layout()
            full_path = os.path.join("plots", self._get_stage_prefix() + filename)
            plt.savefig(full_path)
            self._display_image(self._get_stage_prefix() + filename, "Feature Importance")
            plt.close()
        else:
            print(f"Warning: Model {type(model).__name__} does not have feature_importances_ attribute")

    def plot_model_comparison_advanced(self, results_df, filename):
        metrics = [('Test Accuracy', None), ('Validation Accuracy', None), 
                   ('Real_f1_macro', None), ('Syn_f1_macro', None)]
        models = results_df['Model']
        x = np.arange(len(models))
        width = 0.2
        
        fig, ax = plt.subplots(figsize=(14, 6))
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        
        for i, (metric, std_col) in enumerate(metrics):
            means = results_df[metric].values
            bars = ax.bar(x + i*width, means, width, label=metric, color=colors[i%len(colors)], alpha=0.8)
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{height:.3f}', 
                       ha='center', va='bottom', rotation=90, fontsize=8)
        
        ax.set_xlabel('Model')
        ax.set_ylabel('Score')
        ax.set_title('Model Comparison')
        ax.set_xticks(x + width * (len(metrics)-1)/2)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        full_path = os.path.join("plots", self._get_stage_prefix() + filename)
        plt.savefig(full_path, dpi=300, bbox_inches='tight')
        self._display_image(self._get_stage_prefix() + filename, "Model Comparison")
        plt.close()

    def plot_class_distribution_comparison(self, y_real, y_syn, class_names, filename):
        df_plot = pd.DataFrame({
            'Real': np.bincount(y_real), 
            'Synthetic': np.bincount(y_syn)
        }, index=class_names)
        df_plot.plot(kind='bar', figsize=(10, 6))
        plt.title('Class Distribution: Real vs Synthetic')
        plt.xlabel('BP Category')
        plt.ylabel('Count')
        plt.xticks(rotation=45)
        plt.legend()
        plt.tight_layout()
        full_path = os.path.join("plots", self._get_stage_prefix() + filename)
        plt.savefig(full_path)
        self._display_image(self._get_stage_prefix() + filename, "Class Distribution Comparison")
        plt.close()

    def plot_cv_results_comparison(self, cv_real, cv_syn, metric_names, filename):
        real_means = []
        syn_means = []
        real_stds = []
        syn_stds = []
        
        for metric in metric_names:
            key = f'test_{metric}'
            real_means.append(np.mean(cv_real[key]))
            syn_means.append(np.mean(cv_syn[key]))
            real_stds.append(np.std(cv_real[key]))
            syn_stds.append(np.std(cv_syn[key]))
        
        x = np.arange(len(metric_names))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(12, 7))
        bars1 = ax.bar(x - width/2, real_means, width, label='Real Data', 
                       color='#2E86AB', alpha=0.8, yerr=real_stds, 
                       capsize=5, error_kw={'linewidth': 2, 'elinewidth': 2})
        bars2 = ax.bar(x + width/2, syn_means, width, label='Synthetic Data', 
                       color='#A23B72', alpha=0.8, yerr=syn_stds, 
                       capsize=5, error_kw={'linewidth': 2, 'elinewidth': 2})
        
        ax.set_xlabel('Evaluation Metrics', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Cross-Validation Performance: Real vs Synthetic Data', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace('_macro', '').replace('_', ' ').title() for m in metric_names], 
                          rotation=45, ha='right')
        ax.legend(fontsize=11, loc='upper left', bbox_to_anchor=(1, 1))
        ax.grid(axis='y', linestyle='--', alpha=0.3)
        ax.set_ylim([0, 1.1])
        
        # Add value labels on bars
        for bars, means in [(bars1, real_means), (bars2, syn_means)]:
            for bar, val in zip(bars, means):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.02, 
                       f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # Add performance difference annotation
        for i, (real, syn) in enumerate(zip(real_means, syn_means)):
            diff = real - syn
            color = 'green' if diff > 0 else 'red'
            ax.text(x[i], max(real, syn) + 0.05, 
                   f'Δ = {diff:+.3f}', ha='center', va='bottom', 
                   fontsize=9, color=color, fontweight='bold')
        
        plt.tight_layout()
        full_path = os.path.join("plots", self._get_stage_prefix() + filename)
        plt.savefig(full_path, dpi=300, bbox_inches='tight')
        self._display_image(self._get_stage_prefix() + filename, "CV Results Comparison")
        plt.close()
        
        # Return the differences for further analysis
        return real_means, syn_means, real_stds, syn_stds

    def plot_cv_comprehensive_comparison(self, cv_results_dict, model_names, filename):
        """
        Create comprehensive bar chart comparing CV performance across models
        for both real and synthetic data
        """
        metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
        n_models = len(model_names)
        n_metrics = len(metrics)
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx]
            x = np.arange(n_models)
            width = 0.35
            
            real_scores = []
            syn_scores = []
            real_stds = []
            syn_stds = []
            
            for model in model_names:
                if model in cv_results_dict:
                    real_scores.append(np.mean(cv_results_dict[model]['real'][f'test_{metric}']))
                    syn_scores.append(np.mean(cv_results_dict[model]['syn'][f'test_{metric}']))
                    real_stds.append(np.std(cv_results_dict[model]['real'][f'test_{metric}']))
                    syn_stds.append(np.std(cv_results_dict[model]['syn'][f'test_{metric}']))
                else:
                    real_scores.append(0)
                    syn_scores.append(0)
                    real_stds.append(0)
                    syn_stds.append(0)
            
            bars1 = ax.bar(x - width/2, real_scores, width, label='Real Data', 
                          color='#2E86AB', alpha=0.8, yerr=real_stds, 
                          capsize=3, error_kw={'linewidth': 1.5})
            bars2 = ax.bar(x + width/2, syn_scores, width, label='Synthetic Data', 
                          color='#A23B72', alpha=0.8, yerr=syn_stds, 
                          capsize=3, error_kw={'linewidth': 1.5})
            
            ax.set_xlabel('Models', fontsize=11, fontweight='bold')
            ax.set_ylabel('Score', fontsize=11, fontweight='bold')
            ax.set_title(f'CV {metric.replace("_macro", "").replace("_", " ").title()} Comparison', 
                        fontsize=12, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(model_names, rotation=45, ha='right', fontsize=9)
            ax.legend(fontsize=10)
            ax.grid(axis='y', linestyle='--', alpha=0.3)
            ax.set_ylim([0, 1.05])
            
            # Add value labels
            for bars, scores in [(bars1, real_scores), (bars2, syn_scores)]:
                for bar, val in zip(bars, scores):
                    if val > 0:
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01, 
                               f'{val:.3f}', ha='center', va='bottom', fontsize=8)
        
        plt.suptitle('Comprehensive Cross-Validation Performance Comparison\nReal vs Synthetic Data Across All Models', 
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        full_path = os.path.join("plots", self._get_stage_prefix() + filename)
        plt.savefig(full_path, dpi=300, bbox_inches='tight')
        self._display_image(self._get_stage_prefix() + filename, "Comprehensive CV Comparison")
        plt.close()
        
        # Create summary statistics table
        summary_data = []
        for model in model_names:
            if model in cv_results_dict:
                for metric in metrics:
                    real_mean = np.mean(cv_results_dict[model]['real'][f'test_{metric}'])
                    real_std = np.std(cv_results_dict[model]['real'][f'test_{metric}'])
                    syn_mean = np.mean(cv_results_dict[model]['syn'][f'test_{metric}'])
                    syn_std = np.std(cv_results_dict[model]['syn'][f'test_{metric}'])
                    diff = real_mean - syn_mean
                    
                    summary_data.append({
                        'Model': model,
                        'Metric': metric,
                        'Real_Score': f"{real_mean:.4f} ± {real_std:.4f}",
                        'Synthetic_Score': f"{syn_mean:.4f} ± {syn_std:.4f}",
                        'Difference': f"{diff:+.4f}",
                        'Real_Better': '✓' if diff > 0 else '✗'
                    })
        
        summary_df = pd.DataFrame(summary_data)
        print("\n" + "="*80)
        print("CROSS-VALIDATION PERFORMANCE SUMMARY (Real vs Synthetic)")
        print("="*80)
        print(summary_df.to_string(index=False))
        
        return summary_df

    def train(self):
        print("\n" + "="*80)
        print("HYPERTENSION PREDICTION MODEL TRAINING PIPELINE")
        print("="*80)
        
        # STAGE 1: Data Acquisition
        self.stage += 1
        print(f"\n{'='*60}")
        print(f"STAGE {self.stage}: Dataset Search")
        print('-'*60)
        heart = fetch_ucirepo(id=45)
        df = pd.concat([heart.data.features, heart.data.targets], axis=1)
        print(f"Dataset: UCI Heart Disease Dataset (ID=45)")
        print(f"   - Rows: {len(df)} | Columns: {len(df.columns)}")
        print(f"   - Features: {list(df.columns)[:5]}...")
        
        # STAGE 2: Data Preparation & Labeling
        self.stage += 1
        print(f"\n{'='*60}")
        print(f"STAGE {self.stage}: Dataset Preparation")
        print('-'*60)
        initial_rows = len(df)
        df.dropna(inplace=True)
        df.drop_duplicates(inplace=True)
        print(f"After cleaning: {len(df)} rows (removed {initial_rows - len(df)} rows)")
        
        # Create BP category based on trestbps
        df["bp_category"] = df["trestbps"].apply(self.classify_bp)
        df = df[df["bp_category"] != "unknown"]
        
        # Handle rare classes
        crisis_count = len(df[df["bp_category"] == "hypertensive_crisis"])
        if crisis_count < 5:
            print(f"Warning: 'hypertensive_crisis' has only {crisis_count} samples")
            print("Merging 'hypertensive_crisis' into 'stage2_hypertension'")
            df.loc[df["bp_category"] == "hypertensive_crisis", "bp_category"] = "stage2_hypertension"
        
        print("\nClass Distribution:")
        class_counts = df['bp_category'].value_counts()
        for cls, count in class_counts.items():
            print(f"   - {cls}: {count} ({count/len(df)*100:.1f}%)")
        
        # Plot class distribution
        plt.figure(figsize=(10, 6))
        sns.countplot(x=df["bp_category"], order=class_counts.index)
        plt.title("Class Distribution in Original Dataset", fontsize=14)
        plt.xticks(rotation=45)
        plt.tight_layout()
        full_path = os.path.join("plots", self._get_stage_prefix() + "class_distribution.png")
        plt.savefig(full_path)
        self._display_image(self._get_stage_prefix() + "class_distribution.png", "Original Class Distribution")
        plt.close()
        
        # Correlation heatmap
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        print(f"\nNumeric columns ({len(numeric_cols)}): {numeric_cols[:10]}...")
        self.plot_correlation_heatmap(df, numeric_cols, "Correlation Heatmap", "correlation_heatmap.png")
        
        # STAGE 3: Feature Engineering
        self.stage += 1
        print(f"\n{'='*60}")
        print(f"STAGE {self.stage}: Feature Engineering")
        print('-'*60)
        X = df.drop(columns=["bp_category"])
        y = df["bp_category"]
        
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)
        print(f"Target encoding:")
        for i, cls in enumerate(self.label_encoder.classes_):
            print(f"   - {cls}: {i}")
        
        # Encode categorical features
        categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
        numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
        print(f"Numeric features ({len(numeric_features)}): {numeric_features[:10]}...")
        print(f"Categorical features ({len(categorical_features)}): {categorical_features}")
        
        X_encoded = X.copy()
        for col in categorical_features:
            X_encoded[col] = LabelEncoder().fit_transform(X[col].astype(str))
        
        # Handle class imbalance
        counts = pd.Series(y_encoded).value_counts()
        min_class_count = counts.min()
        print(f"\nClass imbalance detected:")
        for i, cls in enumerate(self.label_encoder.classes_):
            print(f"   - {cls}: {counts[i]} samples")
        
        if min_class_count < 3:
            sampler = RandomOverSampler(random_state=42)
            sampler_name = "RandomOverSampler"
        else:
            sampler = SMOTE(random_state=42, k_neighbors=min(5, min_class_count-1))
            sampler_name = "SMOTE"
        
        print(f"\nUsing {sampler_name} to balance classes")
        X_resampled, y_resampled = sampler.fit_resample(X_encoded, y_encoded)
        print(f"   - After resampling: {len(X_resampled)} rows")
        print(f"   - New class distribution: {np.bincount(y_resampled)}")
        
        # STAGE 4: Synthetic Data Generation
        self.stage += 1
        print(f"\n{'='*60}")
        print(f"STAGE {self.stage}: Synthetic Data Generation (Generative AI)")
        print('-'*60)
        
        dataset2 = pd.DataFrame(X_resampled, columns=X_encoded.columns)
        dataset2["target"] = y_resampled
        
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(dataset2)
        
        print("Training TVAE Synthesizer...")
        tvae = TVAESynthesizer(metadata, epochs=200)  # Reduced epochs for faster training
        tvae.fit(dataset2)
        
        synthetic_data = tvae.sample(len(dataset2))
        print(f"Generated {len(synthetic_data)} synthetic samples")
        
        y_syn = synthetic_data["target"].values
        self.plot_class_distribution_comparison(y_resampled, y_syn, 
                                                self.label_encoder.classes_, 
                                                "class_distribution_comparison.png")
        
        # STAGE 5: Data Splitting
        self.stage += 1
        print(f"\n{'='*60}")
        print(f"STAGE {self.stage}: Data Splitting")
        print('-'*60)
        
        X_train, X_temp, y_train, y_temp = train_test_split(
            X_resampled, y_resampled, test_size=0.3, stratify=y_resampled, random_state=42
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
        )
        
        print(f"Split configuration:")
        print(f"   - Training: {len(X_train)} samples ({len(X_train)/len(X_resampled)*100:.1f}%)")
        print(f"   - Validation: {len(X_val)} samples ({len(X_val)/len(X_resampled)*100:.1f}%)")
        print(f"   - Testing: {len(X_test)} samples ({len(X_test)/len(X_resampled)*100:.1f}%)")
        
        # STAGE 6: Scaling
        self.stage += 1
        print(f"\n{'='*60}")
        print(f"STAGE {self.stage}: Feature Scaling")
        print('-'*60)
        
        X_train_numeric_before = X_train[numeric_features].values.copy()
        
        self.scaler = RobustScaler()
        X_train[numeric_features] = self.scaler.fit_transform(X_train[numeric_features])
        X_val[numeric_features] = self.scaler.transform(X_val[numeric_features])
        X_test[numeric_features] = self.scaler.transform(X_test[numeric_features])
        
        print(f"Applied RobustScaler to {len(numeric_features)} numeric features")
        self.plot_feature_distributions(
            X_train_numeric_before, 
            X_train[numeric_features].values, 
            numeric_features[:5], 
            "Numeric Features", 
            "scaling_effect.png"
        )
        
        # STAGE 7: Feature Extraction (PCA + LDA)
        self.stage += 1
        print(f"\n{'='*60}")
        print(f"STAGE {self.stage}: Feature Extraction (PCA + LDA)")
        print('-'*60)
        
        # PCA for dimensionality reduction
        self.pca = PCA(n_components=0.95)
        X_train_pca = self.pca.fit_transform(X_train[numeric_features])
        X_val_pca = self.pca.transform(X_val[numeric_features])
        X_test_pca = self.pca.transform(X_test[numeric_features])
        
        print(f"PCA: {len(numeric_features)} -> {self.pca.n_components_} components")
        print(f"   - Explained variance ratio: {np.sum(self.pca.explained_variance_ratio_):.4f}")
        
        print("\nPCA Explained Variance per component:")
        print("   Component | Variance Ratio | Cumulative")
        print("   " + "-"*40)
        cumulative = np.cumsum(self.pca.explained_variance_ratio_)
        for i, (ev, cum) in enumerate(zip(self.pca.explained_variance_ratio_, cumulative)):
            print(f"   PC{i+1:2d}      | {ev:.4f}         | {cum:.4f}")
        
        self.plot_pca_loadings(self.pca, numeric_features, n_components=self.pca.n_components_, filename="pca_loadings.png")
        
        # LDA for classification-focused feature extraction
        self.lda = LinearDiscriminantAnalysis()
        X_train_lda = self.lda.fit_transform(X_train_pca, y_train)
        X_val_lda = self.lda.transform(X_val_pca)
        X_test_lda = self.lda.transform(X_test_pca)
        
        print(f"LDA: {self.pca.n_components_} -> {X_train_lda.shape[1]} components")
        
        if X_train_lda.shape[1] >= 2:
            self.plot_lda_scatter(X_train_lda, y_train, self.label_encoder.classes_, 
                                  "lda_scatter.png", show_centroids=True)
        
        # Combine LDA components with categorical features
        X_train_final = np.hstack([X_train_lda, X_train[categorical_features].values])
        X_val_final = np.hstack([X_val_lda, X_val[categorical_features].values])
        X_test_final = np.hstack([X_test_lda, X_test[categorical_features].values])
        
        print(f"Final features: {X_train_final.shape[1]} dimensions (LDA + categorical)")
        
        # Transform synthetic data using the same pipeline
        X_syn = synthetic_data.drop(columns=["target"])
        X_syn[numeric_features] = self.scaler.transform(X_syn[numeric_features])
        X_syn_pca = self.pca.transform(X_syn[numeric_features])
        X_syn_lda = self.lda.transform(X_syn_pca)
        X_syn_final = np.hstack([X_syn_lda, X_syn[categorical_features].values])
        
        print(f"Synthetic data transformed: {X_syn_final.shape}")
        
        # STAGE 8: Model Training & Evaluation
        self.stage += 1
        print(f"\n{'='*60}")
        print(f"STAGE {self.stage}: Algorithm Selection & Training")
        print('-'*60)
        
        models = {
            "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "SVM": SVC(probability=True, random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(random_state=42),
            "XGBoost": XGBClassifier(eval_metric='mlogloss', random_state=42)
        }
        
        scoring = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        cv_results_list = []
        best_model = None
        best_score = 0
        best_name = ""
        
        for idx, (name, model) in enumerate(models.items(), 1):
            print(f"\n[{idx}/{len(models)}] Training {name}...")
            model.fit(X_train_final, y_train)
            
            val_acc = accuracy_score(y_val, model.predict(X_val_final))
            test_acc = accuracy_score(y_test, model.predict(X_test_final))
            
            cv_real = cross_validate(model, X_train_final, y_train, cv=skf, 
                                     scoring=scoring, return_train_score=False)
            cv_syn = cross_validate(model, X_syn_final, y_syn, cv=skf, 
                                   scoring=scoring, return_train_score=False)
            
            self.cv_results_dict[name] = {'real': cv_real, 'syn': cv_syn}
            cv_results_list.append({
                "Model": name,
                "Test Accuracy": test_acc,
                "Validation Accuracy": val_acc,
                "Real_f1_macro": np.mean(cv_real['test_f1_macro']),
                "Real_f1_macro_std": np.std(cv_real['test_f1_macro']),
                "Syn_f1_macro": np.mean(cv_syn['test_f1_macro']),
                "Syn_f1_macro_std": np.std(cv_syn['test_f1_macro'])
            })
            
            print(f"   Validation Acc: {val_acc:.4f} | Test Acc: {test_acc:.4f}")
            print(f"   Real Data F1 (CV): {np.mean(cv_real['test_f1_macro']):.4f}")
            print(f"   Synthetic F1 (CV): {np.mean(cv_syn['test_f1_macro']):.4f}")
            
            if test_acc > best_score:
                best_score = test_acc
                best_model = model
                best_name = name
        
        # STAGE 9: Results Analysis
        self.stage += 1
        print(f"\n{'='*60}")
        print(f"STAGE {self.stage}: Results Analysis")
        print('-'*60)
        
        cv_df = pd.DataFrame(cv_results_list)
        print("\nMODEL COMPARISON SUMMARY:")
        display_df = cv_df[['Model', 'Test Accuracy', 'Validation Accuracy', 'Real_f1_macro', 'Syn_f1_macro']].copy()
        display_df.columns = ['Model', 'Test Acc', 'Val Acc', 'Real F1 (CV)', 'Syn F1 (CV)']
        display_df = display_df.sort_values('Test Acc', ascending=False)
        print(display_df.to_string(index=False))
        
        self.plot_model_comparison_advanced(cv_df, "model_comparison_advanced.png")
        
        # Plot CV results comparison for the best model
        best_model_name = cv_df.iloc[0]['Model']
        print(f"\n{'='*60}")
        print(f"DETAILED CV ANALYSIS FOR BEST MODEL: {best_model_name}")
        print('-'*60)
        
        # Plot detailed CV comparison
        real_means, syn_means, real_stds, syn_stds = self.plot_cv_results_comparison(
            self.cv_results_dict[best_model_name]['real'],
            self.cv_results_dict[best_model_name]['syn'],
            scoring,
            f"cv_comparison_{best_model_name.replace(' ', '_')}.png"
        )
        
        # Plot comprehensive comparison across all models
        model_names = list(models.keys())
        self.plot_cv_comprehensive_comparison(
            self.cv_results_dict, 
            model_names,
            "cv_comprehensive_comparison.png"
        )
        
        # Final evaluation on test set
        y_pred = best_model.predict(X_test_final)
        print(f"\nBEST MODEL: {best_name}")
        print(f"   Test Accuracy: {best_score:.4f}")
        
        print("\nCLASSIFICATION REPORT:")
        print(classification_report(y_test, y_pred, target_names=self.label_encoder.classes_))
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.label_encoder.classes_,
                    yticklabels=self.label_encoder.classes_,
                    annot_kws={'size': 12})
        plt.title(f'Confusion Matrix - {best_name}', fontsize=14)
        plt.xlabel('Predicted', fontsize=12)
        plt.ylabel('Actual', fontsize=12)
        plt.tight_layout()
        full_path = os.path.join("plots", self._get_stage_prefix() + "confusion_matrix.png")
        plt.savefig(full_path)
        self._display_image(self._get_stage_prefix() + "confusion_matrix.png", "Confusion Matrix")
        plt.close()
        
        # Visualization Grid (PCA 2D visualization)
        pca_2d = PCA(n_components=2)
        X_2d = pca_2d.fit_transform(X_test_final)
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        axes[0].scatter(X_2d[:, 0], X_2d[:, 1], c=y_test, cmap='tab10', alpha=0.6)
        axes[0].set_title('True Labels')
        axes[0].set_xlabel('PC1'), axes[0].set_ylabel('PC2')
        
        axes[1].scatter(X_2d[:, 0], X_2d[:, 1], c=y_pred, cmap='tab10', alpha=0.6)
        axes[1].set_title('Predicted Labels')
        axes[1].set_xlabel('PC1'), axes[1].set_ylabel('PC2')
        
        correct = (y_test == y_pred)
        colors = ['green' if c else 'red' for c in correct]
        axes[2].scatter(X_2d[:, 0], X_2d[:, 1], c=colors, alpha=0.6)
        axes[2].set_title('Correct (Green) vs Incorrect (Red)')
        axes[2].set_xlabel('PC1'), axes[2].set_ylabel('PC2')
        
        plt.tight_layout()
        full_path = os.path.join("plots", self._get_stage_prefix() + "visualization_grid.png")
        plt.savefig(full_path)
        self._display_image(self._get_stage_prefix() + "visualization_grid.png", "Test Data Visualization")
        plt.close()
        
        # Feature Importance
        lda_names = [f'LDA Component {i+1}' for i in range(X_train_lda.shape[1])]
        feature_names = lda_names + categorical_features
        self.plot_feature_importance(best_model, feature_names, "feature_importance.png")
        
        # STAGE 10: Grid Search Optimization
        self.stage += 1
        print(f"\n{'='*60}")
        print(f"STAGE {self.stage}: Grid Search Optimization")
        print('-'*60)
        
        # Hyperparameter tuning for the best model
        print(f"\nPerforming Grid Search optimization for {best_name}...")
        
        param_grids = {
            "Random Forest": {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            "Logistic Regression": {
                'C': [0.1, 1, 10],
                'solver': ['lbfgs', 'liblinear'],
                'max_iter': [1000, 2000]
            },
            "SVM": {
                'C': [0.1, 1, 10],
                'kernel': ['rbf', 'linear'],
                'gamma': ['scale', 'auto']
            },
            "Gradient Boosting": {
                'n_estimators': [100, 200],
                'learning_rate': [0.05, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            },
            "XGBoost": {
                'n_estimators': [100, 200],
                'learning_rate': [0.05, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'subsample': [0.8, 1.0]
            }
        }
        
        if best_name in param_grids:
            print(f"\nSearching hyperparameter space for {best_name}...")
            print(f"Parameters to search: {list(param_grids[best_name].keys())}")
            
            grid_search = GridSearchCV(
                best_model.__class__(random_state=42),
                param_grids[best_name],
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                scoring='f1_macro',
                n_jobs=-1,
                verbose=1
            )
            
            grid_search.fit(X_train_final, y_train)
            
            print(f"\n✓ Grid Search completed!")
            print(f"Best parameters found: {grid_search.best_params_}")
            print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
            
            # Evaluate optimized model
            best_optimized = grid_search.best_estimator_
            y_pred_optimized = best_optimized.predict(X_test_final)
            test_acc_optimized = accuracy_score(y_test, y_pred_optimized)
            
            print(f"\nOptimized model test accuracy: {test_acc_optimized:.4f}")
            
            # Compare with original best model
            improvement = (test_acc_optimized - best_score) / best_score * 100
            if improvement > 0:
                print(f"✓ Performance improved by {improvement:.2f}%")
                best_model = best_optimized
                best_score = test_acc_optimized
                best_name = f"{best_name} (Optimized)"
                
                # Show updated classification report
                print("\nUPDATED CLASSIFICATION REPORT (After Optimization):")
                y_pred_final = best_model.predict(X_test_final)
                print(classification_report(y_test, y_pred_final, target_names=self.label_encoder.classes_))
                
                # Update confusion matrix for optimized model
                cm_optimized = confusion_matrix(y_test, y_pred_final)
                plt.figure(figsize=(10, 8))
                sns.heatmap(cm_optimized, annot=True, fmt='d', cmap='Greens',
                            xticklabels=self.label_encoder.classes_,
                            yticklabels=self.label_encoder.classes_,
                            annot_kws={'size': 12})
                plt.title(f'Confusion Matrix - {best_name}', fontsize=14)
                plt.xlabel('Predicted', fontsize=12)
                plt.ylabel('Actual', fontsize=12)
                plt.tight_layout()
                full_path = os.path.join("plots", self._get_stage_prefix() + "confusion_matrix_optimized.png")
                plt.savefig(full_path)
                self._display_image(self._get_stage_prefix() + "confusion_matrix_optimized.png", f"Confusion Matrix - {best_name}")
                plt.close()
            else:
                print(f"Original model performed better (no improvement)")
        else:
            print(f"\n⚠ Grid Search not available for {best_name}")
        
        # Save model and pipeline
        model_path = os.path.join("ml_models", f"best_model_{best_name.replace(' ', '_')}.pkl")
        save_dict = {
            'model': best_model,
            'scaler': self.scaler,
            'pca': self.pca,
            'lda': self.lda,
            'label_encoder': self.label_encoder,
            'numeric_features': numeric_features,
            'categorical_features': categorical_features
        }
        
        # Add grid search info if available
        if best_name in param_grids:
            save_dict['best_params'] = grid_search.best_params_
            save_dict['best_cv_score'] = grid_search.best_score_
        
        joblib.dump(save_dict, model_path)
        print(f"\nModel and pipeline saved to: {model_path}")
        
        print(f"\n{'='*80}")
        print("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
        print('='*80)
        print(f"\nFINAL SUMMARY:")
        print(f"   Best Model: {best_name}")
        print(f"   Test Accuracy: {best_score:.4f}")
        if best_name in param_grids and 'Optimized' in best_name:
            print(f"   Best Parameters: {grid_search.best_params_}")
            print(f"   Best CV Score: {grid_search.best_score_:.4f}")
        print(f"   Generated {len(self.plots_generated)} visualization plots")
        print(f"   Model saved: {model_path}")
        print('='*80)

if __name__ == "__main__":
    trainer = HypertensionTrainer()
    trainer.train()