# Social ODE — Controlled v0.4.1 Ablation (VAE preserved)

## Τι διορθώσαμε

Αυτό το πείραμα συνδυάζει **τις πέντε παραλλαγές του ΠΑΛΙΟΥ v0.4.1** με
**ΕΠΑΝΑΧΡΗΣΙΜΟΠΟΙΗΣΗ των ήδη εκπαιδευμένων controlled baselines v0.3**, χωρίς νέα εκπαίδευση.

**Το VAE είναι ΥΠΟΧΡΕΩΤΙΚΟ για όλες τις εκδόσεις v0.4** και ΔΕΝ υπάρχει επιλογή `no-vae`.
Το VAE περιλαμβάνει `mu`, `logvar`, reparameterization κατά την εκπαίδευση και KL loss.
Η διάσταση latent διατηρείται σε **16**.

Το v0.3 δεν περιέχει VAE (είναι διαφορετική αρχιτεκτονική) — αυτό δεν
επηρεάζει την αξιολόγηση ADE/FDE στο ίδιο test set, αλλά σημαίνει ότι η σύγκριση
`v03-social` με `v04-full` αφορά το **σύνολο** των αρχιτεκτονικών διαφορών, όχι
το καθαρό αποτέλεσμα μεμονωμένου στοιχείου.

## Παραλλαγές

| Variant | Spatial attention | Temporal attention | Social latent ODE | VAE |
|---|---|---|---|---|
| `v04-full` | ✓ | ✓ | ✓ | ✓ |
| `v04-no-ode-social` | ✓ | ✓ | × | ✓ |
| `v04-no-spatial` | × | ✓ | ✓ | ✓ |
| `v04-no-temporal` | ✓ | × | ✓ | ✓ |
| `v04-no-social` | × | ✓ | × | ✓ |

Προστίθενται στο `comparison.png` από το προηγούμενο `raw_results.csv` δύο **ήδη εκπαιδευμένα controlled v0.3 baselines**:
- `v03-none-matched`: χωρίς Social, περίπου ίδιο parameter count με `v03-social`
- `v03-social`: social field του v0.3, με ήδη υπάρχοντα αποτελέσματα από το προηγούμενο controlled πείραμα

## Ελεγχόμενες συνθήκες

- **Ίδιος generator συνθετικών τροχιών** του v0.3, ίδιο train/test split ανά seed.
- **48 training scenes / 12 held-out scenes**, **3 agents ανά σκηνή**.
- **180 epochs** ανά παραλλαγή × seed, seeds **42,43,44**.
- **Adam**, learning rate `0.003`, ίδιο gradient mode `direct` (ή προαιρετικά `adjoint`).
- **RK4** fixed step `0.2s`, ίδιος χρόνος cutoff `t=2s`.
- Ιστορικό `0,0.4,0.8,1.2,1.6,2.0s`, forecast `2.4,2.8,3.2,3.6,4.0s`.
- Κοινό prediction objective **future XY MSE**. Για όλα τα v0.4 προστίθεται **0.001 × KL(VAE)**, ενώ τα v0.3 δεν έχουν VAE.
- Κοινή αξιολόγηση **ADE, FDE** στις ίδιες 5 μελλοντικές χρονικές στιγμές.
- Προβλέψεις v0.4 στο evaluation με `z=mu`· καμία διαρροή μελλοντικών θέσεων στην είσοδο.

**Περιορισμός:** αφαίρεση Spatial/Temporal/Social αφαιρεί επίσης παραμέτρους,
οπότε η σύγκριση απομονώνει την *αφαίρεση μηχανισμού*, όχι πλήρως τη
χωρητικότητα δικτύου. Κοινός αριθμός epochs δεν εγγυάται ίδια σύγκλιση.
Τα αποτελέσματα ισχύουν πρώτα απ' όλα για αυτά τα συνθετικά δεδομένα.

## Windows

Αποσυμπίεσε το ZIP σε νέο φάκελο δίπλα στις υπάρχουσες εκδόσεις.
Άνοιξε τερματικό μέσα στον φάκελο και εκτέλεσε:

```powershell
py -m pip install -r requirements.txt
py -m pip install pytest
py -m pytest -q tests
```

Γρήγορος έλεγχος λειτουργίας (2 epochs μόνο, **όχι για συμπεράσματα**):

```powershell
py benchmark.py --models v03-social,v04-full --seeds 42 --epochs 2 --gradient direct
```

**ΠΛΗΡΕΣ ΣΥΓΚΡΙΣΙΜΟ ablation με ΜΟΝΟ 15 ΝΕΕΣ εκπαιδεύσεις (5 v0.4 × 3 seeds):**

Το ήδη ολοκληρωμένο προηγούμενο πείραμα βρίσκεται στον φάκελο `social_ode_controlled_v04/results/controlled_direct_ep180_s42-43-44_b8327cf` σύμφωνα με το προηγούμενο screenshot. Επιβεβαίωσε το ακριβές όνομα φακέλου στα Windows και χρησιμοποίησε το δικό του `raw_results.csv`:

```powershell
py benchmark.py --seeds 42,43,44 --epochs 180 --gradient direct --baseline-results "..\social_ode_controlled_v04\results\controlled_direct_ep180_s42-43-44_b8327cf\raw_results.csv"
```

Το `--baseline-results` εισάγει ΜΟΝΟ τις εγγραφές των `v03-none-matched` και `v03-social`, για ΟΛΑ τα seeds. Δεν τα εκπαιδεύει. Ελέγχει υποχρεωτικά και το διπλανό `study_config.json` ως προς dataset, χρονικό ορίζοντα, epochs, optimizer learning rate, solver και seeds. Αν τα στοιχεία δεν ταιριάζουν, η σύγκριση **σταματά με σαφές σφάλμα**.

Αν θέλεις ΜΟΝΟ τις 5 παραλλαγές του v0.4 χωρίς να εισαχθούν baselines στο κοινό γράφημα:

```powershell
py benchmark.py --seeds 42,43,44 --epochs 180 --gradient direct
```

Το `run_full_windows.bat` περιέχει το παράδειγμα με τον γνωστό φάκελο των παλιών αποτελεσμάτων (διόρθωσε αν έχει άλλο όνομα). Η χρήση 2 epochs για γρήγορη δοκιμή δεν θα μπορεί να συνδυαστεί με παλιές εγγραφές 180 epochs, όπως πρέπει.

## Αρχεία αποτελεσμάτων

- `results/controlled_.../comparison.png`: **όλα τα v0.3 baselines και v0.4 ablations** σε κοινό γράφημα.
- `results/controlled_.../v04_ablation.png`: μόνο **τα πέντε** όπως στο παλιό v0.4.1.
- `results/controlled_.../paired_ade.png`: ανά seed σύγκριση.
- `summary.csv`: μέσοι ADE/FDE + τυπικές αποκλίσεις.
- `raw_results.csv`: ανά seed μετρικές, χρόνοι, πλήθος παραμέτρων.
- `study_config.json`: πλήρεις ρυθμίσεις.
- `{model}/seed_X/model.pt` και `training.csv` για κάθε run.

**Μη συγκρίνεις το παλιό ablation_adjoint_ep100 με αυτό το πείραμα**. Επανεκπαιδεύουμε μόνο τα v0.4 μοντέλα. Τα v0.3 baselines επαναχρησιμοποιούνται ΜΟΝΟ από το ήδη ολοκληρωμένο controlled direct ep180 πείραμα.
