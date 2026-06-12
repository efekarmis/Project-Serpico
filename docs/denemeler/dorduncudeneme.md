(data_simulator_env) C:\Users\atabe\Projects\Project_Serpico\src\sentinel>python train_golden_test.py

████████████████████████████████████████████████████████████
  PROJECT SERPICO — ALTIN TEST (GOLDEN TEST)
  GNN (Sentinel) vs XGBoost: Senaryo Bazlı Karşılaştırma
████████████████████████████████████████████████████████████
  Cihaz: cuda

============================================================
  1. VERİ YÜKLEME
============================================================
  183 günlük dosya bulundu.
  Toplam işlem   : 1,754,689
  Fraud oranı    : 0.95%
  Senaryolar     : [0, 1, 2, 3, 4, 5]
    S1 fraud: 970
    S2 fraud: 9,072
    S3 fraud: 4,631
    S4 fraud: 1,097
    S5 fraud: 883

============================================================
  2. FEATURE ENGINEERING + TEMPORAL SPLIT
============================================================
Feature engineering başlıyor...
  ✓ Dairesel saat kodlaması tamamlandı
  ✓ Amount z-score tamamlandı
  ✓ customer_tx_freq_1d tamamlandı
  ✓ customer_tx_freq_7d tamamlandı
  ✓ terminal_tx_freq_1d tamamlandı
  ✓ terminal_tx_freq_7d tamamlandı
  ✓ terminal_risk_1d tamamlandı
  ✓ terminal_risk_7d tamamlandı
  ✓ customer_avg_amount_7d tamamlandı
  ✓ amount_to_customer_avg_ratio tamamlandı
  ✓ is_weekend tamamlandı
  ✓ customer_unique_terminals_7d tamamlandı
  ✓ terminal_unique_customers_7d tamamlandı

Feature engineering tamamlandı → 16 özellik türetildi.

  Temporal Split:
    Train :  1,237,086  (gün 0-128)
    Val   :    258,406  (gün 129-155)
    Test  :    259,197  (gün 156-182)
Scaler → fit: 1,237,086 train örneği | transform: 1,754,689 toplam örnek
  Ölçeklenen özellik sayısı: 16
Node feature hesaplaması başlıyor (sadece train verisi)...
  Train işlem sayısı: 1,237,086
  ✓ Müşteri özellikleri: 5000 düğüm
  ✓ Terminal özellikleri: 10000 düğüm

Node features tamamlandı → shape: [15000, 5]
  15000 düğüm × 5 özellik

============================================================
  3. XGBOOST BASELINE EĞİTİMİ
============================================================
  Feature boyutu     : 26
  scale_pos_weight   : 106.8  (1,225,605 neg / 11,481 pos)
  Eğitim süresi      : 11.2s
  Genel Test AUROC   : 0.6487
  Genel Test AUPRC   : 0.3042
  Senaryo ağırlığı: 1,980 S4/S5 kenarına 2x ağırlık

  Graf yapısı: 15,000 düğüm, 1,754,689 kenar

============================================================
  4. SENTINEL (GNN) EĞİTİMİ  (Full-Graph)
============================================================

  SentinelV3(
  node_proj:  5d → 128d
  Layer 1:    SAGEConv(128 → 128) — geniş tarama
  Layer 2:    GATv2Conv(128 → 32×4=128) — seçici dikkat
  Layer 3:    GATv2Conv(128 → 32×4=128) — derin dikkat
  classifier: 272d → MLP(3-layer) → 2d
  dropout:    0.15
  params:     144,578 total (144,578 trainable)
)
  FocalLoss(gamma=2.0, alpha=[1.0, 104.4])

  Train kenarı     : 1,237,086
  Edge batch boyutu: 65,536  (19 batch/epoch)
  Epochs: 150 | Early Stop Patience: 25
  ───────────────────────────────────────────────────────
  Epoch 001 ★ Loss: 0.2892 | AUPRC: 0.0116 | AUROC: 0.5537
  Epoch 002 ★ Loss: 0.0662 | AUPRC: 0.0150 | AUROC: 0.5980
  Epoch 003 ★ Loss: 0.0583 | AUPRC: 0.0312 | AUROC: 0.6288
  Epoch 004 ★ Loss: 0.0547 | AUPRC: 0.1151 | AUROC: 0.6830
  Epoch 005 ★ Loss: 0.0507 | AUPRC: 0.2197 | AUROC: 0.7002
  Epoch 006 ★ Loss: 0.0479 | AUPRC: 0.2778 | AUROC: 0.7028
  Epoch 007 ★ Loss: 0.0466 | AUPRC: 0.3038 | AUROC: 0.7048
C:\actions-runner\_work\pytorch\pytorch\pytorch\aten\src\ATen\native\cuda\ScatterGatherKernel.cu:164: block: [133,0,0], thread: [86,0,0] Assertion `idx_dim >= 0 && idx_dim < index_size && "scatter gather kernel index out of bounds"` failed.
Traceback (most recent call last):
  File "C:\Users\atabe\Projects\Project_Serpico\src\sentinel\train_golden_test.py", line 628, in <module>
    main()
  File "C:\Users\atabe\Projects\Project_Serpico\src\sentinel\train_golden_test.py", line 597, in main
    model, graph_data = train_sentinel(graph_data)
  File "C:\Users\atabe\Projects\Project_Serpico\src\sentinel\train_golden_test.py", line 342, in train_sentinel
    loss.backward()
  File "C:\Users\atabe\anaconda3\envs\data_simulator_env\lib\site-packages\torch\_tensor.py", line 647, in backward
    torch.autograd.backward(
  File "C:\Users\atabe\anaconda3\envs\data_simulator_env\lib\site-packages\torch\autograd\__init__.py", line 354, in backward
    _engine_run_backward(
  File "C:\Users\atabe\anaconda3\envs\data_simulator_env\lib\site-packages\torch\autograd\graph.py", line 829, in _engine_run_backward
    return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
torch.AcceleratorError: CUDA error: device-side assert triggered
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.