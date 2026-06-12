"""
Orion Dashboard — Formatlama Yardımcıları
==========================================
Sayı, tutar ve renk formatlama fonksiyonları.
"""


def format_currency(amount):
    """Tutarı TL formatına çevirir. Örn: 12450.5 → '₺12.450'"""
    if amount >= 1_000_000:
        return f"₺{amount / 1_000_000:.1f}M"
    elif amount >= 1_000:
        return f"₺{amount / 1_000:.1f}K"
    else:
        return f"₺{amount:,.0f}"


def format_percentage(value):
    """Oranı yüzde formatına çevirir. Örn: 0.1494 → '%14.9'"""
    return f"%{value * 100:.1f}"


def fraud_risk_color(fraud_density):
    """Fraud yoğunluğuna göre renk döndürür."""
    if fraud_density >= 0.10:
        return "#ef4444"   # Kırmızı — kritik
    elif fraud_density >= 0.05:
        return "#f59e0b"   # Turuncu — yüksek
    elif fraud_density >= 0.02:
        return "#eab308"   # Sarı — orta
    else:
        return "#10b981"   # Yeşil — düşük


def fraud_risk_label(fraud_density):
    """Fraud yoğunluğuna göre risk etiketi döndürür."""
    if fraud_density >= 0.10:
        return "🔴 Kritik"
    elif fraud_density >= 0.05:
        return "🟠 Yüksek"
    elif fraud_density >= 0.02:
        return "🟡 Orta"
    else:
        return "🟢 Düşük"


def threat_type_label(threat_type):
    """Tehdit tipini Türkçe etikete çevirir."""
    labels = {
        'S4_organized_crime': '🕸️ Organize Çete',
        'S5_courier_network': '🏃 Kurye Ağı',
        'unknown': '❓ Bilinmiyor',
    }
    return labels.get(threat_type, threat_type)


def threat_type_short(threat_type):
    """Tehdit tipinin kısa kodunu döndürür."""
    codes = {
        'S4_organized_crime': 'S4',
        'S5_courier_network': 'S5',
        'unknown': '??',
    }
    return codes.get(threat_type, '??')
