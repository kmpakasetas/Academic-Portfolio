import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, roc_auc_score
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression


nltk.download('stopwords')


print("--- Φόρτωση Δεδομένων ---")
df = pd.read_csv('emails.csv')


df = df.sample(frac=1, random_state=42).reset_index(drop=True)


train_set = df.iloc[:2000].copy()
val_set = df.iloc[2000:3000].copy()
test_set = df.iloc[3000:].copy()


y_train = train_set['spam']
y_val = val_set['spam']
y_test = test_set['spam']

print(f"Δείγματα Train: {len(train_set)}, Val: {len(val_set)}, Test: {len(test_set)}")


print("\n--- 1. Καθαρισμός Κειμένου ---")
stop_words = set(stopwords.words('english'))

def clean_text(text):
   
    text = re.sub(r'[^\w\s]', '', text)
    
    text = text.lower()
    
    words = text.split()
    filtered_words = [w for w in words if w not in stop_words]
    return " ".join(filtered_words)


train_set['clean_text'] = train_set['text'].apply(clean_text)
val_set['clean_text'] = val_set['text'].apply(clean_text)
test_set['clean_text'] = test_set['text'].apply(clean_text)

print("Ο καθαρισμός ολοκληρώθηκε.")


print("\n--- 2. Ταξινομητής Naïve Bayes ---")

vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(train_set['clean_text'])
X_val_vec = vectorizer.transform(val_set['clean_text'])


nb = MultinomialNB()
nb.fit(X_train_vec, y_train)
y_pred_nb = nb.predict(X_val_vec)
y_prob_nb = nb.predict_proba(X_val_vec)[:, 1]


print(classification_report(y_val, y_pred_nb))

auc_score = roc_auc_score(y_val, y_prob_nb)
print(f"AUC Score: {auc_score:.4f}")


print("\n--- 3. Δημιουργία Embeddings (Sentence Transformers) ---")

model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')


X_train_emb = model.encode(train_set['clean_text'].tolist())
X_val_emb = model.encode(val_set['clean_text'].tolist())
X_test_emb = model.encode(test_set['clean_text'].tolist())

print(f"Διάσταση Embeddings: {X_train_emb.shape}")


print("\n--- 4. Ταξινόμηση K-NN ---")
k_candidates = [1, 3, 5, 7, 9]
best_k = k_candidates[0]
best_acc = 0

for k in k_candidates:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_emb, y_train)
    score = knn.score(X_val_emb, y_val)
    print(f"K={k}, Accuracy={score:.4f}")
    
    if score > best_acc:
        best_acc = score
        best_k = k

print(f"Το K που δίνει το καλύτερο αποτέλεσμα είναι: {best_k}")


print("\n--- 5. Ταξινομητής SVM (Linear, Poly, RBF) ---")
kernels = ['linear', 'poly', 'rbf']
best_svm_acc = 0
best_kernel = 'linear'
best_svm_model = None 

for kern in kernels:
    svm = SVC(kernel=kern)
    svm.fit(X_train_emb, y_train)
    acc = svm.score(X_val_emb, y_val)
    print(f"Kernel: {kern}, Accuracy: {acc:.4f}")
    
    if acc > best_svm_acc:
        best_svm_acc = acc
        best_kernel = kern

print(f"Καλύτερος πυρήνας SVM: {best_kernel}")


print("\n--- 6. PCA (90%, 95%, 99%) και επανέλεγχος SVM ---")
variances = [0.90, 0.95, 0.99]

for var in variances:
    pca = PCA(n_components=var)
    X_train_pca = pca.fit_transform(X_train_emb)
    X_val_pca = pca.transform(X_val_emb)
    
    print(f"PCA {var*100}% -> Νέα διάσταση: {X_train_pca.shape[1]}")
    
    
    svm_pca = SVC(kernel=best_kernel)
    svm_pca.fit(X_train_pca, y_train)
    acc_pca = svm_pca.score(X_val_pca, y_val)
    print(f"  Accuracy με PCA ({var}): {acc_pca:.4f}")


print("\n--- 7. PCA (10 διαστάσεις) & Λογιστική Παλινδρόμηση ---")
pca_10 = PCA(n_components=10)
X_train_10 = pca_10.fit_transform(X_train_emb)
X_val_10 = pca_10.transform(X_val_emb)

log_reg = LogisticRegression()
log_reg.fit(X_train_10, y_train)
log_acc = log_reg.score(X_val_10, y_val)

print(f"Logistic Regression Accuracy (10 dims): {log_acc:.4f}")