# Social ODE Lab — Βήμα 1: Neural ODE με Adjoint (v0.2)

Αυτό το project είναι **ξεχωριστό, εκπαιδευτικό βήμα** για τη διπλωματική με βάση το paper:

Song Wen, Hao Wang, Dimitris Metaxas, *Social ODE: Multi-agent Trajectory Forecasting with Neural Ordinary Differential Equations*, ECCV 2022.

## Τι κάνει (και τι ΔΕΝ κάνει)

- Μαθαίνει με ένα μικρό νευρωνικό δίκτυο τη διαφορική εξίσωση `dh/dt = fθ(h)`.
- Χρησιμοποιεί **πραγματικό ODE solver** (`torchdiffeq`) και δυνατότητα `odeint_adjoint`.
- Συνθέτει 24 τροχιές για εκπαίδευση στο `t=0..3s` από το αναλυτικό σύστημα περιστροφής με απόσβεση, και κρατά **άλλη αρχική θέση εκτός εκπαίδευσης**.
- Ελέγχει την πρόβλεψη της άγνωστης τροχιάς στο `t=0..6s`. Η περίοδος `3..6s` είναι *extrapolation* πέρα από τον χρονικό ορίζοντα εκπαίδευσης.
- Σώζει γράφημα πραγματικής/προβλεπόμενης τροχιάς, loss ανά epoch, CSV, metrics και weights.
- Συγκρίνει **Direct differentiation** με **Adjoint Sensitivity** χρησιμοποιώντας τον ίδιο αριθμητικό ολοκληρωτή RK4 και σταθερό χρονικό βήμα.

**Δεν είναι ακόμη** το Social ODE των συγγραφέων: δεν έχει πολλούς αλληλεπιδρώντες agents, Transformer Encoder, VAE, latent 128D, αλληλεπιδράσεις της εξίσωσης (7), εκπαίδευση σε πραγματικές τροχιές ή σύνδεση Pygame. Το 2D state `(x,y)` είναι η ίδια η φυσική θέση, όχι ο 128D latent space του paper.

## Εγκατάσταση (Windows, Python 3.12, VS Code)

1. Αποσυμπίεσε το ZIP (περιέχει **απευθείας** τα αρχεία, όχι δεύτερο ίδιο υποφάκελο).
2. Άνοιξε τον νέο φάκελο `social_ode_neural_ode_v02` στο VS Code.
3. Εκτέλεσε **ξεχωριστά** τις παρακάτω εντολές στο terminal:

```powershell
py -m pip install -r requirements.txt
py neural_ode_demo.py --gradient adjoint
```

> Εγκατάσταση PyTorch: είναι αρκετά μεγάλο πακέτο και μπορεί να αργήσει. Απαιτεί Internet την πρώτη φορά. Σε περίπτωση προβλήματος στην εγκατάσταση του PyTorch, δες https://pytorch.org/get-started/locally/ και επέλεξε Windows / Pip / Python / CPU.

**Αποτελέσματα:** δημιουργείται ο φάκελος `results/adjoint` με:

- `trajectory.png`: πραγματική vs προβλεπόμενη τροχιά **νέου agent** και χρονική εξέλιξη x/y.
- `training_loss.png`: σφάλμα εκπαίδευσης.
- `predictions.csv`: τιμές ανά χρονική στιγμή για έλεγχο ή χρήση στην επόμενη εφαρμογή.
- `metrics.json`: MSE εκπαίδευσης, ADE/FDE σε συνθετικές μονάδες, χρόνος εκπαίδευσης, GPU memory εφόσον χρησιμοποιήθηκε CUDA.
- `neural_ode_weights.pt`: τα εκπαιδευμένα βάρη του νευρωνικού μοντέλου.

Αν θέλεις να τρέξεις τη **Direct** μέθοδο:

```powershell
py neural_ode_demo.py --gradient direct --output results/direct
```

Για να τρέξεις και τις δύο και να συγκρίνεις χρόνους / ADE:

```powershell
py compare_methods.py
```

Για πιο σύντομη δοκιμή:

```powershell
py neural_ode_demo.py --gradient adjoint --epochs 50
```

Η εκπαίδευση για 50 epochs μπορεί να μην συγκλίνει ακόμη τόσο καλά όσο στην προεπιλογή 220 epochs. Τα αποτελέσματα εξαρτώνται από τη συσκευή.

Για προαιρετική CUDA GPU:

```powershell
py neural_ode_demo.py --gradient adjoint --device cuda
```

Χρειάζεται συμβατή NVIDIA GPU, κατάλληλη έκδοση PyTorch με CUDA και drivers. Αλλιώς χρησιμοποίησε CPU.

## Τι μαθαίνει το μοντέλο

Η συνθετική δυναμική αναφοράς είναι:

```text
 dx/dt = -0.12*x - 1.15*y
 dy/dt =  1.15*x - 0.12*y
```

Ωστόσο το νευρωνικό **δεν βλέπει** αυτές τις δύο εξισώσεις· βλέπει **μόνο** τις παρατηρημένες θέσεις της συνθετικής τροχιάς. Προσεγγίζει τη γενική `dh/dt=fθ(h)` μέσω εκπαίδευσης.

Ο ODE solver ολοκληρώνει το αποτέλεσμα του νευρωνικού δικτύου, που δίνει το *παράγωγο* της κατάστασης. Μετά το MSE γίνεται `loss.backward()`:

- `--gradient direct`: αυτόματη διαφοροποίηση μέσα από τα βήματα του RK4.
- `--gradient adjoint`: επίλυση συζυγούς ODE κατά το backward (με χρήση `odeint_adjoint`).

Ο Adam ενημερώνει τα βάρη και στις δύο περιπτώσεις.

### Metrics

- `final_train_mse`: μέσο τετραγωνικό σφάλμα πάνω στα εκπαιδευτικά σημεία (συνθετικά δεδομένα).
- `heldout_ade_t0_to_train_end`: μέση Ευκλείδεια απόσταση της πρόβλεψης και της αληθινής τροχιάς για *άγνωστη αρχική θέση*, στο εύρος χρόνου 0–3s.
- `heldout_ade_extrapolation`: ίδια απόσταση για το εύρος 3–6s, χωρίς το ακριβές t=3.
- `heldout_fde_at_eval_end`: απόσταση των τελικών θέσεων στο t=6s.

**Αυτές οι μετρικές είναι σε αφηρημένες μονάδες θέσης — όχι μέτρα.** Δεν είναι συγκρίσιμες με ADE/FDE αποτελέσματα του paper σε inD/highD/rounD.

### Σημαντικές επιστημονικές παρατηρήσεις

- To *adjoint* δεν σημαίνει απαραίτητα μεγαλύτερη ακρίβεια. Αλλάζει τη μέθοδο υπολογισμού κλίσεων, όχι τον ορισμό της δυναμικής.
- Το adjoint μπορεί να εξοικονομήσει μνήμη αλλά να χρειάζεται περισσότερο χρόνο και να δώσει ελαφρώς διαφορετικά gradients λόγω numerical backward integration.
- Σε CPU δεν μετράμε αληθινή peak memory της PyTorch με το παρόν script. Σε CUDA καταγράφεται `torch.cuda.max_memory_allocated`. Δύο διαφορετικά runs δεν είναι εξαντλητικό benchmark.
- Η παρούσα πρόβλεψη ξεκινά από τη γνωστή αρχική `(x0,y0)` του νέου agent. **Δεν** χρησιμοποιεί ιστορικό παράθυρο παρατηρήσεων ούτε encoder — αυτά θα προστεθούν στη σταδιακή αναπαραγωγή του paper.

## Έλεγχοι

```powershell
py -m unittest discover -s tests -v
```

Αν υπάρχει `torchdiffeq`, ελέγχει επίσης ότι τα direct και adjoint gradients είναι κοντά σε ένα μικρό δοκιμαστικό πρόβλημα.

## Project structure

```text
social_ode_neural_ode_v02/
  neural_ode_demo.py        # Δεδομένα, μοντέλο, solver, training, metrics και plots
  compare_methods.py       # Δύο ανεξάρτητα runs από ίδιο seed, σύγκριση
  requirements.txt
  run_adjoint_windows.bat
  run_compare_windows.bat
  tests/test_core.py
  README.md
```

## Επόμενα στάδια

1. Καταγραφή multi-agent τροχιών από το Pygame (CSV) και προετοιμασία πραγματικών datasets.
2. Εισαγωγή multi-agent latent dynamics και του όρου αλληλεπίδρασης της Eq. (7).
3. Spatio-Temporal Encoder και VAE/ELBO, KL, prediction MSE.
4. Σύνδεση trained inference με Pygame και dynamic attractors / repellers.
5. Συγκρίσεις με ίδια test cases, baseline, original social και βελτιωμένο μοντέλο.
