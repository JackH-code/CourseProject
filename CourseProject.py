import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer, OneHotEncoder
from sklearn.metrics import confusion_matrix, classification_report, f1_score

np.random.seed(42)

#Sets a folder to sa
# ve figures to in the same directory
BASE_DIR= Path(__file__).resolve().parent
FIG_DIR= BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)



#Load and Clean Data
def dataloading():
    search_dirs= [BASE_DIR,Path.cwd(), Path.home() / "Downloads"]
    dataset_loc= None

    for folder in search_dirs:
        for name in ["games.csv"]:
            if (folder / name).exists():
                dataset_loc = folder / name
                break
        if dataset_loc is not None:
            break

    if dataset_loc is None:
        raise FileNotFoundError("Could not find games.csv in current folder or Downloads.")

    df= pd.read_csv(dataset_loc)

    # Fix Kaggle CSV header bug where Discount and DLC count merged
    if "DiscountDLC count" in df.columns:
        df= pd.read_csv(dataset_loc, index_col=False)
        fixed_cols= []
        for col in df.columns:
            if col == "DiscountDLC count":
                fixed_cols.extend(["Discount", "DLC count"])
            else:
                fixed_cols.append(col)
        df= pd.read_csv(dataset_loc, skiprows=1, names=fixed_cols, index_col=False)

    #Filter out games with fewer than 20 reviews
    df["Total Reviews"] = df["Positive"] + df["Negative"]
    df= df[df["Total Reviews"] >= 20].copy()
    df= df.dropna(subset=["Estimated owners", "Price", "Release date"]).copy()

    #Commercial Reach 0= Low 1= Moderate 2= High
    def commercial_reach(owner_val):
        match= re.search(r"\d+", str(owner_val).replace(",", ""))
        lower_bound= int(match.group()) if match else 0
        if lower_bound < 20000:
            return 0
        elif lower_bound < 100000:
            return 1
        else:
            return 2

    df["target_reach"] = df["Estimated owners"].apply(commercial_reach)

    #Player Reception 0= Negative, 1= Mixed, 2= Positive
    df["positive_ratio"] = df["Positive"] / df["Total Reviews"]

    def player_reception(ratio):
        if ratio < 0.40:
            return 0
        elif ratio < 0.70:
            return 1
        else:
            return 2

    df["target_reception"] = df["positive_ratio"].apply(player_reception)
    return df


def feature_matrix(df):
    dates= pd.to_datetime(df["Release date"], format="mixed", errors="coerce")
    df["Release_Year"] = dates.dt.year.fillna(dates.dt.year.median())
    df["Release_Month"] = dates.dt.month.fillna(6)

    df["Is_Free"] = (df["Price"] == 0).astype(int)
    df["Log_Price"] = np.log1p(df["Price"])
    df["Windows"] = df["Windows"].astype(int)
    df["Mac"] = df["Mac"].astype(int)
    df["Linux"] = df["Linux"].astype(int)
    df["Platform_Count"] = df["Windows"] + df["Mac"] + df["Linux"]

    def count_languages(val):
        if pd.isna(val):
            return 0
        try:
            if isinstance(val, str) and val.startswith("["):
                return len(ast.literal_eval(val))
            return len(str(val).split(","))
        except Exception:
            return 1

    df["Num_Languages"] = df["Supported languages"].apply(count_languages)
    df["Has_Website"] = df["Website"].notna().astype(int)

    def encode_top_k(series, prefix, k):
        parsed_list= []
        for val in series.fillna(""):
            if isinstance(val, str) and val.startswith("["):
                try:
                    parsed_list.append([x.strip() for x in ast.literal_eval(val)])
                except Exception:
                    parsed_list.append([])
            else:
                parsed_list.append([x.strip() for x in str(val).split(",") if x.strip()])

        counts = pd.Series([item for sub in parsed_list for item in sub]).value_counts()
        top_k = set(counts.head(k).index)
        filtered = [[item for item in sub if item in top_k] for sub in parsed_list]

        mlb = MultiLabelBinarizer()
        encoded = mlb.fit_transform(filtered)
        cols = [f"{prefix}_{c}" for c in mlb.classes_]
        return pd.DataFrame(encoded, columns=cols, index=series.index)

    genres_df= encode_top_k(df["Genres"], "Genre", k=12)
    tags_df= encode_top_k(df["Tags"], "Tag", k=20)

    numeric_cols= [
        "Price", "Log_Price", "Is_Free", "Required age", "DLC count",
        "Windows", "Mac", "Linux", "Platform_Count", "Achievements",
        "Release_Year", "Release_Month", "Num_Languages", "Has_Website"
    ]
    df[numeric_cols] = df[numeric_cols].fillna(0)

    return pd.concat([df[numeric_cols], genres_df, tags_df], axis=1)



#Split and Scale Data 
def get_preprocessed_data(X_df, y_series):
    X= X_df.values
    y= y_series.values

    X_trn, X_tst, y_trn, y_tst = train_test_split(X, y, train_size=0.8, random_state=42, stratify=y)
    X_trn, X_vld, y_trn, y_vld = train_test_split(X_trn, y_trn, train_size=0.8, random_state=42, stratify=y_trn)

    scaler= StandardScaler()
    X_trn= scaler.fit_transform(X_trn)
    X_vld= scaler.transform(X_vld)
    X_tst= scaler.transform(X_tst)

    return X_trn, y_trn.reshape(-1, 1), X_vld, y_vld.reshape(-1, 1), X_tst, y_tst.reshape(-1, 1)



#Metrics and Plotting 
def accuracy(y, y_hat):
    return float(np.mean(y.flatten() == y_hat.flatten()))


def plot_confusion_matrix(y, y_hat, class_names, title, filename):
    cfm= confusion_matrix(y.flatten(), y_hat.flatten())
    labels= [class_names[i] for i in sorted(class_names.keys())]
    cfm_df= pd.DataFrame(cfm, index=labels, columns=labels)

    plt.figure(figsize=(6.5, 5))
    sns.heatmap(cfm_df, annot=True, fmt="d", cmap="Blues")
    plt.title(title)
    plt.ylabel("Actual Class")
    plt.xlabel("Predicted Class")
    plt.tight_layout()
    plt.savefig(FIG_DIR / filename, dpi=300)
    plt.close()


def plot_learning_curves(trn_loss, vld_loss, title, filename):
    plt.figure(figsize=(8, 4.5))
    plt.plot(trn_loss, label="Training Loss")
    plt.plot(vld_loss, label="Validation Loss", linestyle="--")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Negative Log-Likelihood Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / filename, dpi=300)
    plt.close()


#Softmax Regression Model
def softmax(Z):
    Z_shifted= Z - np.max(Z, axis=1, keepdims=True)
    exp_Z = np.exp(Z_shifted)
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)


def nll_loss(Y_onehot, probs):
    probs_clipped= np.clip(probs, 1e-12, 1.0)
    return -np.mean(np.sum(Y_onehot * np.log(probs_clipped), axis=1))


def get_batches(N, batch_size):
    indices= np.random.permutation(N)
    for start in range(0, N, batch_size):
        yield indices[start:start + batch_size]


class SoftmaxRegression:
    def __init__(self, alpha=0.05, batch_size=256, epochs=40, l2_reg=1e-3):
        self.alpha= alpha
        self.batch_size= batch_size
        self.epochs= epochs
        self.l2_reg= l2_reg
        self.W = None
        self.b = None
        self.trn_loss = []
        self.vld_loss = []

    def fit(self, X, y, X_vld=None, y_vld=None):
        encoder = OneHotEncoder(sparse_output=False)
        Y_onehot = encoder.fit_transform(y.reshape(-1, 1))
        if y_vld is not None:
            Y_vld_onehot = encoder.transform(y_vld.reshape(-1, 1))

        N, M = X.shape
        K = Y_onehot.shape[1]
        self.W= np.random.randn(M, K) * 0.01
        self.b= np.zeros((1, K))
        self.trn_loss, self.vld_loss = [], []

        for _ in range(self.epochs):
            for batch_idx in get_batches(N, self.batch_size):
                X_b= X[batch_idx]
                Y_b= Y_onehot[batch_idx]

                Z= X_b @ self.W + self.b
                probs= softmax(Z)

                dZ= (probs - Y_b) / len(batch_idx)
                dW= (X_b.T @ dZ) + self.l2_reg * self.W
                db= np.sum(dZ, axis=0, keepdims=True)

                self.W -= self.alpha * dW
                self.b -= self.alpha * db

            self.trn_loss.append(nll_loss(Y_onehot, softmax(X @ self.W + self.b)))
            if X_vld is not None:
                self.vld_loss.append(nll_loss(Y_vld_onehot, softmax(X_vld @ self.W + self.b)))
        return self

    def predict(self, X):
        probs= softmax(X @ self.W + self.b)
        return np.argmax(probs, axis=1).reshape(-1, 1)



#2-Layer Neural Network Model
class NeuralNetwork:
    def __init__(self, hidden_neurons=64, alpha=0.05, batch_size=256, epochs=40):
        self.hidden_neurons= hidden_neurons
        self.alpha= alpha
        self.batch_size= batch_size
        self.epochs= epochs
        self.W1, self.b1, self.W2, self.b2 = None, None, None, None
        self.trn_loss, self.vld_loss = [], []

    def init_weights(self, input_dim, num_classes):
        self.W1= np.random.randn(input_dim, self.hidden_neurons) * np.sqrt(1.0 / input_dim)
        self.b1= np.zeros((1, self.hidden_neurons))
        self.W2= np.random.randn(self.hidden_neurons, num_classes) * np.sqrt(1.0 / self.hidden_neurons)
        self.b2= np.zeros((1, num_classes))

    def forward(self, X):
        Z1= X @ self.W1 + self.b1
        A1= np.tanh(Z1)
        Z2= A1 @ self.W2 + self.b2
        A2= softmax(Z2)
        return Z1, A1, Z2, A2

    def fit(self, X, y, X_vld=None, y_vld=None):
        encoder= OneHotEncoder(sparse_output=False)
        Y_onehot= encoder.fit_transform(y.reshape(-1, 1))
        if y_vld is not None:
            Y_vld_onehot = encoder.transform(y_vld.reshape(-1, 1))

        N, M = X.shape
        K = Y_onehot.shape[1]
        self.init_weights(M, K)
        self.trn_loss, self.vld_loss = [], []

        for _ in range(self.epochs):
            for batch_idx in get_batches(N, self.batch_size):
                X_b= X[batch_idx]
                Y_b= Y_onehot[batch_idx]
                m= len(batch_idx)

                Z1, A1, Z2, A2 = self.forward(X_b)

                dZ2= (A2 - Y_b) / m
                dW2= A1.T @ dZ2
                db2= np.sum(dZ2, axis=0, keepdims=True)

                dA1= dZ2 @ self.W2.T
                dZ1= dA1 * (1.0 - np.tanh(Z1) ** 2)
                dW1= X_b.T @ dZ1
                db1= np.sum(dZ1, axis=0, keepdims=True)

                self.W2 -= self.alpha * dW2
                self.b2 -= self.alpha * db2
                self.W1 -= self.alpha * dW1
                self.b1 -= self.alpha * db1

            _, _, _, trn_probs = self.forward(X)
            self.trn_loss.append(nll_loss(Y_onehot, trn_probs))
            if X_vld is not None:
                _, _, _, vld_probs = self.forward(X_vld)
                self.vld_loss.append(nll_loss(Y_vld_onehot, vld_probs))
        return self

    def predict(self, X):
        _, _, _, probs = self.forward(X)
        return np.argmax(probs, axis=1).reshape(-1, 1)

#Run Experiments and Save Plots
def experiment(X_df, y_series, class_names, task_title):
    slug= task_title.lower().replace(" ", "_")
    print(f"\n{task_title}")

    X_trn, y_trn, X_vld, y_vld, X_tst, y_tst = get_preprocessed_data(X_df, y_series)
    print(f"Train: {X_trn.shape[0]}  Validation: {X_vld.shape[0]} Test: {X_tst.shape[0]}")

    softmax_model = SoftmaxRegression(alpha=0.05, batch_size=256, epochs=40, l2_reg=1e-3)

    softmax_model.fit(X_trn, y_trn, X_vld, y_vld)
    softmax_pred = softmax_model.predict(X_tst)

    nn_model = NeuralNetwork(hidden_neurons=64, alpha=0.05, batch_size=256, epochs=40)
    nn_model.fit(X_trn, y_trn, X_vld, y_vld)

    nn_pred= nn_model.predict(X_tst)

    target_labels= [class_names[i] for i in sorted(class_names.keys())]

    for name, preds in [("Softmax Regression", softmax_pred), ("2-Layer Neural Network", nn_pred)]:
        accu= accuracy(y_tst, preds)
        macro= f1_score(y_tst, preds, average="macro")
        print(f"\n{name}: Accuracy: {accu:.4f} Macro F1: {macro:.4f}")
        print(classification_report(y_tst, preds, target_names=target_labels, digits=4))

    plot_learning_curves(
        softmax_model.trn_loss, softmax_model.vld_loss,
        f"Softmax Regression Loss ({task_title})", f"lcurve_softmax_{slug}.png"
    )
    plot_learning_curves(
        nn_model.trn_loss, nn_model.vld_loss,
        f"Neural Network Loss ({task_title})", f"lcurve_nn_{slug}.png"
    )
    plot_confusion_matrix(
        y_tst, softmax_pred, class_names,
        f"Softmax Confusion Matrix ({task_title})", f"cm_softmax_{slug}.png"
    )
    plot_confusion_matrix(
        y_tst, nn_pred, class_names,
        f"Neural Network Confusion Matrix ({task_title})", f"cm_nn_{slug}.png"
    )

    mean_abs_weights = np.mean(np.abs(softmax_model.W), axis=1)
    top_idx= np.argsort(mean_abs_weights)[-15:]
    plt.figure(figsize=(9, 5.5))
    plt.barh(X_df.columns[top_idx], mean_abs_weights[top_idx], color="blue")
    plt.xlabel("Mean |Weight| Across Classes")
    plt.title(f"Top 15 Feature Weights for Softmax Regression ({task_title})")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"weights_softmax_{slug}.png", dpi=300)
    plt.close()

    return softmax_model



df_steam = dataloading()
features = feature_matrix(df_steam)
print(f"Samples: {len(df_steam)}  Features: {features.shape[1]}")

reach_classes = {0: "Low Reach 0-20k", 1: "Moderate Reach 20k-100k", 2: "High Reach 100k+"}
reception_classes = {0: "Negative <40%", 1: "Mixed 40-69%", 2: "Positive >=70%"}

reach_softmax = experiment(features, df_steam["target_reach"], reach_classes, "Commercial Reach")
reception_softmax = experiment(features, df_steam["target_reception"], reception_classes, "Player Reception")

#Feature Comparison
weights_df = pd.DataFrame({
    "Feature": features.columns,
    "High_Reach_Weight": reach_softmax.W[:, 2],
    "Positive_Reception_Weight": reception_softmax.W[:, 2],
})
weights_df["Combined"] = np.abs(weights_df["High_Reach_Weight"]) + np.abs(weights_df["Positive_Reception_Weight"])

top_features = weights_df.sort_values("Combined", ascending=False).head(15).iloc[::-1]
y_pos = np.arange(len(top_features))
height = 0.38

plt.figure(figsize=(10, 7))
plt.barh(y_pos + height / 2, top_features["High_Reach_Weight"], height, label="High Commercial Reach (100k+)", color="steelblue")
plt.barh(y_pos - height / 2, top_features["Positive_Reception_Weight"], height, label="Positive Reception (>=70%)", color="seagreen")
plt.axvline(0, color="black", linewidth=0.9)
plt.yticks(y_pos, top_features["Feature"])
plt.xlabel("Learned Softmax Weight (+ Helps Success, - Hurts Success)")
plt.title("Commercial Reach vs. Player Reception: Feature Driver Comparison")
plt.legend()
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "comparison_feature_drivers.png", dpi=300)
plt.close()



