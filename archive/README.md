# Project Serpico — Arşiv

Bu klasör, projenin aktif akışından çıkarılmış ancak **silinmeyen**
dosyaları barındırır. Her dosyanın ilk satırında arşive alınma sebebi
yorum olarak belirtilmiştir.

## İçerik

| Dosya | Arşive Alınma Sebebi |
|-------|----------------------|
| `notebooks/01_Data_Exploration.ipynb` | İlk keşif notebook'u — veri pipeline'ı artık `generate_data.py` üzerinden yönetiliyor |
| `notebooks/02_Model_Training_GraphSAGE.ipynb` | V1 GraphSAGE training notebook'u — model SentinelV3'e yükseltildi |
| `notebooks/03_Sentinel_V2.ipynb` | V2 Sentinel training notebook'u — production `train_golden_test.py`'ye taşındı |
| `simulator/generate_data.ipynb` | Notebook versiyonu — `simulator/generate_data.py` aktif olarak kullanılıyor |
| `src/sentinel/notebook_integration_example.py` | V2 dönemi entegrasyon örneği — V3 mimarisine geçildi |
| `docs/ilkdeneme.md` | Boş dosya — içerik hiç girilmedi |

## Kural

- Bu klasördeki dosyalar **çalıştırılmaz**, **import edilmez**.
- Yalnızca geçmiş referans ve araştırma amaçlıdır.
- Gerçekten silinmesi gerekiyorsa bu README güncellenerek kayıt tutulmalıdır.
