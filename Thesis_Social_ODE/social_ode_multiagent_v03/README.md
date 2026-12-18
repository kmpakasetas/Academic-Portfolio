# Social ODE Lab v0.3 — Multi-Agent Neural ODE (εκπαιδευτικό prototype)

Σταδιακή υλοποίηση εμπνευσμένη από την εργασία των **Song Wen, Hao Wang και Dimitris Metaxas**, *Social ODE: Multi-agent Trajectory Forecasting with Neural Ordinary Differential Equations*, ECCV 2022. Το v0.3 υλοποιεί το **νόημα της κοινωνικής αλληλεπίδρασης** της Εξ. (7) και το συγκρίνει με ένα Neural ODE χωρίς αλληλεπιδράσεις. **Δεν αποτελεί ακόμη πιστή αναπαραγωγή του paper.**

## Τι αλλάζει σε σχέση με το v0.2;

- v0.2: Ένας agent με κατάσταση `(x,y)`, μαθημένη εξίσωση `dh/dt = f_theta(h)`.
- **v0.3: Τρεις agents ανά σκηνή (ρυθμιζόμενο), με κοινή εξίσωση για τη δυναμική και μαθημένο όρο αλληλεπίδρασης.**
- Δύο ελεγχόμενες εκδόσεις: `none` (χωρίς interactions) και `social` (με interactions).
- Εκπαίδευση με `odeint_adjoint` (adjoint) **ή** `odeint` (direct) από `torchdiffeq`.
- Ξεχωριστά test scenes που δεν εμφανίζονται στην εκπαίδευση. Μετρικές future ADE/FDE για όλους τους agents και όλα τα test scenes.
- Αποθήκευση γραφημάτων, CSV, JSON και εκπαιδευμένων βαρών.

## Αρχιτεκτονική — τι ακριβώς υλοποιείται

Το νευρωνικό πεδίο (ανά agent `i`) είναι:

```
dh_i/dt = f_theta(h_i)
          + 1/(N-1) * Σ[j!=i] a_i(h_i(0)) ⊙ k_theta(h_i,h_j) / (||h_i-h_j|| + ε)
```

- `h_i=(x_i,y_i)`: **πραγματικές συνθετικές 2D θέσεις**, όχι το latent vector 128 διαστάσεων του paper.
- `f_theta`: MLP προσωπικής δυναμικής, κοινό για όλους τους agents.
- `k_theta`: MLP που δέχεται τη θέση δύο agents και παράγει **διάνυσμα** έντασης αλληλεπίδρασης 2D (στην υλοποίηση είναι bounded με `tanh`).
- `a_i`: θετικό διάνυσμα δύο διαστάσεων από μικρό MLP της **αρχικής θέσης** του agent. Πρόκειται για **εκπαιδευτικό proxy της aggressiveness**: στο paper η συμπεριφορά εκτιμάται από **το ιστορικό της τροχιάς μέσω του encoder**, όχι μόνο από την αρχική θέση.
- `ε=0.15`: αριθμητική σταθεροποίηση όταν δύο agents πλησιάζουν υπερβολικά.
- `1/(N-1)`: κανονικοποίηση δική μας, δεν εμφανίζεται στην εξίσωση (7) του paper. Βοηθά να συγκρίνουμε διαφορετικό πλήθος agents.
- Η μάσκα `j != i` αποκλείει σωστά τον ίδιο agent.

Στο paper, η ένταση επίσης αξιοποιεί προηγούμενες χρονικές παραγώγους, υπάρχει Spatio-Temporal Transformer encoder, VAE, 128D latent states, πραγματικά δεδομένα, και διαφορετικές loss functions. **Αυτά δεν υπάρχουν ακόμη εδώ.**

## Συνθετικά δεδομένα

Για να μπορούμε να ελέγξουμε ότι οι αλληλεπιδράσεις *όντως* έχουν αποτέλεσμα, παράγουμε δεδομένα από ένα γνωστό μαθηματικό σύστημα που συνδυάζει:

- προσωπική κίνηση (περιστροφή και μικρή απόσβεση)
- **εξαρτώμενη από την απόσταση απώθηση μεταξύ agents**.

Το σύστημα παραγωγής δεν δίνεται ως συνάρτηση στο νευρωνικό δίκτυο: το μοντέλο βλέπει μόνο τις προκύπτουσες θέσεις. Οι μονάδες είναι **συνθετικές**, όχι μέτρα και όχι οι τιμές ADE/FDE του ECCV paper.

**Προεπιλογές**: 48 train scenes, 12 διαφορετικά test scenes, 3 agents ανά σκηνή, εκπαίδευση `t=0..2.4s`, αξιολόγηση `t=0..4s`. Μετρούμε future ADE στα δείγματα **μετά** τα 2.4s και FDE στο 4s. Στην αξιολόγηση η πρόβλεψη αρχίζει από το γνωστό `h(0)` και συνεχίζει μέχρι τα 4s — **δεν** τροφοδοτούμε το ιστορικό 0..2.4s σε encoder όπως στο paper.

## Εγκατάσταση σε Windows 10/11, VS Code, Python 3.12

1. Αποσυμπίεσε το ZIP. Τα αρχεία είναι **απευθείας μέσα στον φάκελο** `social_ode_multiagent_v03` (δεν υπάρχει δεύτερος ομώνυμος εσωτερικός φάκελος).
2. Άνοιξε το terminal στον φάκελο με `experiment.py` και `requirements.txt`.
3. Τρέξε τις εντολές **μία-μία**:

```powershell
py -m pip install -r requirements.txt
py experiment.py --interaction social --gradient adjoint
```

Το δεύτερο εκπαιδεύει μόνο το Social μοντέλο με `odeint_adjoint`. Για να συγκρίνεις **με και χωρίς** interaction με τα ίδια δεδομένα/seed:

```powershell
py compare_models.py --gradient adjoint
```

Αυτό εκπαιδεύει **δύο** μοντέλα, επομένως παίρνει περισσότερο χρόνο. Για γρήγορη δοκιμή:

```powershell
py compare_models.py --gradient adjoint --epochs 40
```

Για ίδια σύγκριση με Direct (συχνά γρηγορότερα σε CPU):

```powershell
py compare_models.py --gradient direct
```

Για τεστ της υλοποίησης:

```powershell
py -m unittest discover -s tests -v
```

Η `torchdiffeq` είναι υποχρεωτική για **Adjoint**, ενώ η Direct εκτέλεση χρησιμοποιεί συμβατό εφεδρικό RK4 αν δεν είναι εγκατεστημένη η βιβλιοθήκη.

Για να μειώσεις διάρκεια: `--epochs 80`, `--train-scenes 24`. Τα αποτελέσματα/συμπεράσματα εξαρτώνται από αυτά. Αν έχεις CUDA-enabled PyTorch και NVIDIA GPU, μπορείς να προσθέσεις `--device cuda`.

## Αρχεία project

| Αρχείο | Λειτουργία |
|---|---|
| `social_model.py` | Τα δύο πεδία Neural ODE (με/χωρίς αλληλεπίδραση), RK4 / torchdiffeq |
| `synthetic_data.py` | Παραγωγή ground-truth multi-agent τροχιών |
| `experiment.py` | Εκπαίδευση, adjoint/direct, held-out αξιολόγηση και γραφήματα |
| `compare_models.py` | Ελεγχόμενη σύγκριση με/χωρίς social interaction |
| `tests/test_model.py` | Έλεγχοι διαστάσεων, εξαρτήσεων agents, backprop, outputs, optional adjoint |
| `run_social_windows.bat` | Εγκατάσταση και εκτέλεση social model |
| `run_comparison_windows.bat` | Εγκατάσταση και εκτέλεση σύγκρισης |

## Αποτελέσματα

Ατομική εκπαίδευση: `results/social_adjoint/`.

Σύγκριση: `results/comparison/` με:

- `comparison.json`, `comparison.csv`, `comparison.png`: ADE/FDE και χρόνοι των δύο μεθόδων.
- `none/` και `social/`: καθένας έχει `metrics.json`, `model_weights.pt`, `trajectories.png`, `training_loss.png`, `heldout_scene0.csv`.

Το `trajectories.png` εμφανίζει τις **πραγματικές** και **προβλεπόμενες** τροχιές των agents **ενός held-out σεναρίου**. Οι μετρικές ADE/FDE υπολογίζονται πάνω σε **όλα** τα held-out σενάρια, όχι μόνο σε αυτό που δείχνει το γράφημα.

Στο φάκελο `sample_results_direct/` έχει προστεθεί **προηγούμενο επαληθευμένο παράδειγμα** από την παρούσα εκτέλεση με Direct, 180 epochs, seed 42. Δεν είναι αποτελέσματα από δικό σου run ούτε τεστ της Adjoint.

## Σημαντικοί επιστημονικοί περιορισμοί

1. Η σύγκριση `social` vs `none` εξετάζει συνθετικό πρόβλημα **που περιλαμβάνει εκ κατασκευής κοινωνικές επιδράσεις**. Έτσι περιμένουμε το social να ωφελείται, αλλά η βελτίωση δεν είναι εγγυημένη για κάθε seed ή hyperparameter.
2. Το social μοντέλο έχει **περισσότερες εκπαιδεύσιμες παραμέτρους** από το no-social, άρα η σύγκριση δεν είναι parameter-matched ablation. Για αυστηρή αξιολόγηση θα χρειαστούν capacity controls.
3. Δεν χρησιμοποιούνται πραγματικές καταγραφές οχημάτων και δεν αξιολογείται collision avoidance ή attractor/repeller control.
4. Το `a_i` εδώ δεν ταυτίζεται με το aggressiveness του paper και το `k(i,j)` δεν χρησιμοποιεί προηγούμενες παραγώγους.
5. Για ισχυρά συμπεράσματα απαιτούνται περισσότερα random seeds, σεναριακές κατηγορίες, πραγματικά datasets και χρονισμός/μνήμη σε σταθερό hardware.
6. Ακόμη δεν υπάρχει Pygame integration. Το v0.1 παραμένει χωριστό, μέχρι να έχουμε αξιόπιστο multi-agent μοντέλο.

## Επόμενο πραγματικό βήμα

Μετά τον έλεγχο αυτού του εκπαιδευτικού prototype, θα χρειαστούμε **παράθυρο ιστορικών τροχιών** και **encoder** που παράγει latent αρχική κατάσταση / aggressiveness. Έπειτα προσθήκη VAE loss, πλήρους Social ODE decoder και σύνδεση στο Pygame. Έτσι θα πλησιάσουμε την αρχιτεκτονική της δημοσίευσης, αντί για απλή οπτική μίμηση.
