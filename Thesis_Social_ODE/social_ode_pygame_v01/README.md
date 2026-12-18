# Social ODE Lab — Interactive Simulator (Prototype v0.1)

Πρώτη **διαδραστική έκδοση σε Python/Pygame** της εφαρμογής για τη διπλωματική εργασία με αφετηρία το paper:

> Song Wen, Hao Wang, Dimitris Metaxas, **Social ODE: Multi-agent Trajectory Forecasting with Neural Ordinary Differential Equations**, ECCV 2022.

## Σημαντική επιστημονική διευκρίνιση

Η **v0.1 ΔΕΝ είναι ακόμη υλοποίηση του εκπαιδευμένου Social ODE** του paper. Είναι μια προσομοίωση 2D με χειροκίνητα σχεδιασμένους κανόνες κίνησης (*steering / repulsion baseline*). Χρησιμοποιεί agents, στόχους, στατικά/κινούμενα εμπόδια και αλληλεπιδράσεις, ώστε πρώτα να υλοποιηθεί το γραφικό περιβάλλον και να δοκιμαστεί η εμπειρία χρήσης.

Δεν περιλαμβάνει ακόμη:
- τον Spatio-Temporal Transformer Encoder,
- το VAE/latent state των 128 διαστάσεων,
- το εκπαιδευμένο Social Neural ODE Decoder,
- την εξίσωση (7) στο **latent space**,
- εκπαίδευση σε inD / highD / rounD, πραγματικές προβλέψεις ή ADE.

Οι διακεκομμένες γραμμές είναι **ευθείες-οδηγοί προς τον στόχο** (*goal guides*), όχι προβλεπόμενες τροχιές από AI. Οι έγχρωμες συνεχείς γραμμές είναι οι **πραγματικές καταγεγραμμένες τροχιές** της προσομοίωσης.

## Εγκατάσταση (Windows / VS Code)

1. Κατέβασε και αποσυμπίεσε τον φάκελο του project.
2. **Γρήγορη εκκίνηση:** κάνε διπλό κλικ στο `run_windows.bat` (απαιτείται εγκατεστημένη Python και σύνδεση στο Internet την πρώτη φορά). Εναλλακτικά, άνοιξέ τον στο VS Code (`File → Open Folder`).
3. Άνοιξε το τερματικό (`Terminal → New Terminal`).
4. Βεβαιώσου ότι έχεις Python 3.10+ και εκτέλεσε:

```powershell
py -m pip install -r requirements.txt
py main.py
```

Αν το `py` δεν αναγνωρίζεται, χρησιμοποίησε `python` αντί για `py`.

Προαιρετικά, με virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

Αν το PowerShell εμποδίζει το `Activate.ps1`, μπορείς να παραλείψεις την ενεργοποίηση και να εκτελέσεις:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

## Χειρισμός

| Ενέργεια | Πλήκτρο / ποντίκι |
|---|---|
| Προσθήκη agent | `1` και αριστερό κλικ στον χάρτη |
| Στατικό εμπόδιο | `2` και αριστερό κλικ |
| Κινούμενο εμπόδιο | `3` και αριστερό κλικ |
| Αλλαγή προορισμού επιλεγμένου agent | `4` και κλικ **ή δεξί κλικ** στον χάρτη |
| Διαγραφή αντικειμένου | `5` και κλικ στο αντικείμενο |
| Επιλογή agent | `6` και κλικ στον agent / `Tab` για επόμενο |
| Παύση / συνέχιση | `Space` |
| Επαναφορά αρχικού σεναρίου | `R` |
| Εμφάνιση / απόκρυψη πραγματικής τροχιάς | `T` |
| Εμφάνιση / απόκρυψη γραμμών-οδηγών | `P` |
| Βοήθεια | `H` |
| Μέγεθος επόμενου εμποδίου | Ροδέλα ποντικιού ή `[` / `]` |

Από το δεξί panel αλλάζεις live **maximum speed**, **avoidance strength**, **detection radius**. Η προσομοίωση εκκινεί αυτόματα· μπορείς να τη σταματήσεις με `Space`. Τα νέα εμπόδια μπορούν να μπουν **ενώ τρέχει**.

## Απλουστευμένο μοντέλο κίνησης στην v0.1

Η παρούσα έκδοση χρησιμοποιεί δισδιάστατες μεταβλητές θέσης και ταχύτητας:

```text
d(position_i)/dt = velocity_i

d(velocity_i)/dt = goal_steering_i + obstacle_repulsion_i + agent_repulsion_i
```

Το `goal_steering` κατευθύνει τον agent προς τον στόχο και οι απωθητικοί όροι επιχειρούν να αποφύγουν εμπόδια και άλλους agents. Υπάρχει επίσης ένας απλός γεωμετρικός έλεγχος «μπροστά από τον agent». Ο ολοκληρωτής είναι **semi-implicit Euler**, σε βήματα πραγματικού χρόνου, όχι neural ODE solver. Οι αποστάσεις και η ταχύτητα είναι σε **pixels και pixels/second**, όχι σε μέτρα και m/s.

**Δεν παρέχονται εγγυήσεις μη σύγκρουσης.** Το πεδίο `COLLISIONS` καταμετρά νέες επαφές agent–agent και agent–obstacle (μία φορά ανά έναρξη επαφής), όχι χρόνο επαφής ή collision rate ενός dataset.

## Αρχεία project

```text
social_ode_pygame_v01/
├── main.py                 # Παράθυρο, διάδραση, Pygame renderer
├── engine.py               # 2D φυσική και multi-agent μοντέλο, χωρίς εξαρτήσεις
├── requirements.txt        # pygame
├── run_windows.bat         # γρήγορη εκκίνηση στα Windows
├── tests/
│   └── test_engine.py      # αυτοματοποιημένα unit tests
└── README.md
```

Έλεγχοι χωρίς εγκατάσταση Pygame:

```powershell
python -m unittest discover -s tests -v
```

## Προτεινόμενη εξέλιξη για τη διπλωματική

**v0.2:** Καταγραφή σεναρίων, εξαγωγή τροχιών CSV, μέτρηση ελαχίστων αποστάσεων και συγκρούσεων ανά run.

**v0.3:** Ενσωμάτωση προκαταρκτικού learned Neural ODE, ξεκινώντας από ένα single-agent παράδειγμα και διαχωρισμός προσομοίωσης από inference.

**v0.4:** Αναπαραγωγή της αρχιτεκτονικής του paper: Spatio-Temporal Encoder, πιθανοτικός latent vector, αλληλεπιδράσεις από Eq. (7), decoder, losses και training pipeline με πραγματικά δεδομένα.

**v0.5:** Σενάρια ξαφνικών εμποδίων με attractors/repellers στο latent space, όπως στις Eqs. (12)–(17), και έλεγχος για πιθανές αποκλίσεις από την περιγραφή του paper.

**v1.0:** Σύγκριση baseline vs original Social ODE vs προτεινόμενη βελτίωση, με ίδιες συνθήκες και τεκμηριωμένες μετρικές.

## Αδειοδότηση / δεδομένα

Πρόκειται για ανεξάρτητο εκπαιδευτικό πρωτότυπο εμπνευσμένο από το paper. Δεν περιέχει κώδικα ή εκπαιδευμένα βάρη των συγγραφέων. Τα σενάρια της πρώτης έκδοσης είναι συνθετικά.
