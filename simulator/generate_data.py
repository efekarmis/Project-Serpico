# %%
# Necessary imports for this notebook
import os

import numpy as np
import pandas as pd

import datetime
import time

import random

import matplotlib.pyplot as plt
import seaborn as sns


# %%
def generate_customer_profiles_table(n_customers, random_state=0):
    
    np.random.seed(random_state)
        
    customer_id_properties=[]
    
    # Generate customer properties from random distributions 
    for customer_id in range(n_customers):
        
        x_customer_id = np.random.uniform(0,100)
        y_customer_id = np.random.uniform(0,100)
        
        mean_amount = np.random.uniform(5,100) # Arbitrary (but sensible) value 
        std_amount = mean_amount/2 # Arbitrary (but sensible) value
        
        mean_nb_tx_per_day = np.random.uniform(0,4) # Arbitrary (but sensible) value 
        
        customer_id_properties.append([customer_id,
                                      x_customer_id, y_customer_id,
                                      mean_amount, std_amount,
                                      mean_nb_tx_per_day])
        
    customer_profiles_table = pd.DataFrame(customer_id_properties, columns=['CUSTOMER_ID',
                                                                      'x_customer_id', 'y_customer_id',
                                                                      'mean_amount', 'std_amount',
                                                                      'mean_nb_tx_per_day'])
    
    return customer_profiles_table

# %%
def generate_terminal_profiles_table(n_terminals, random_state=0):
    
    np.random.seed(random_state)
        
    terminal_id_properties=[]
    
    # Generate terminal properties from random distributions 
    for terminal_id in range(n_terminals):
        
        x_terminal_id = np.random.uniform(0,100)
        y_terminal_id = np.random.uniform(0,100)
        
        terminal_id_properties.append([terminal_id,
                                      x_terminal_id, y_terminal_id])
                                       
    terminal_profiles_table = pd.DataFrame(terminal_id_properties, columns=['TERMINAL_ID',
                                                                      'x_terminal_id', 'y_terminal_id'])
    
    return terminal_profiles_table

# %%
def get_list_terminals_within_radius(customer_profile, x_y_terminals, r):
    
    # Use numpy arrays in the following to speed up computations
    
    # Location (x,y) of customer as numpy array
    x_y_customer = customer_profile[['x_customer_id','y_customer_id']].values.astype(float)
    
    # Squared difference in coordinates between customer and terminal locations
    squared_diff_x_y = np.square(x_y_customer - x_y_terminals)
    
    # Sum along rows and compute suared root to get distance
    dist_x_y = np.sqrt(np.sum(squared_diff_x_y, axis=1))
    
    # Get the indices of terminals which are at a distance less than r
    available_terminals = list(np.where(dist_x_y<r)[0])
    
    # Return the list of terminal IDs
    return available_terminals
    

# %%
def generate_transactions_table(customer_profile, start_date = "2018-04-01", nb_days = 10):
    
    customer_transactions = []
    
    random.seed(int(customer_profile.CUSTOMER_ID))
    np.random.seed(int(customer_profile.CUSTOMER_ID))
    
    # For all days
    for day in range(nb_days):
        
        # Random number of transactions for that day 
        nb_tx = np.random.poisson(customer_profile.mean_nb_tx_per_day)
        
        # If nb_tx positive, let us generate transactions
        if nb_tx>0:
            
            for tx in range(nb_tx):
                
                # Time of transaction: Around noon, std 20000 seconds. This choice aims at simulating the fact that 
                # most transactions occur during the day.
                time_tx = int(np.random.normal(86400/2, 20000))
                
                # If transaction time between 0 and 86400, let us keep it, otherwise, let us discard it
                if (time_tx>0) and (time_tx<86400):
                    
                    # Amount is drawn from a normal distribution  
                    amount = np.random.normal(customer_profile.mean_amount, customer_profile.std_amount)
                    
                    # If amount negative, draw from a uniform distribution
                    if amount<0:
                        amount = np.random.uniform(0,customer_profile.mean_amount*2)
                    
                    amount=np.round(amount,decimals=2)
                    
                    if len(customer_profile.available_terminals)>0:
                        
                        terminal_id = random.choice(customer_profile.available_terminals)
                    
                        customer_transactions.append([time_tx+day*86400, day,
                                                      customer_profile.CUSTOMER_ID, 
                                                      terminal_id, amount])
            
    customer_transactions = pd.DataFrame(customer_transactions, columns=['TX_TIME_SECONDS', 'TX_TIME_DAYS', 'CUSTOMER_ID', 'TERMINAL_ID', 'TX_AMOUNT'])
    
    if len(customer_transactions)>0:
        customer_transactions['TX_DATETIME'] = pd.to_datetime(customer_transactions["TX_TIME_SECONDS"], unit='s', origin=start_date)
        customer_transactions=customer_transactions[['TX_DATETIME','CUSTOMER_ID', 'TERMINAL_ID', 'TX_AMOUNT','TX_TIME_SECONDS', 'TX_TIME_DAYS']]
    
    return customer_transactions  
    
    

# %%
def generate_dataset(n_customers = 10000, n_terminals = 1000000, nb_days=90, start_date="2018-04-01", r=5):
    
    start_time=time.time()
    customer_profiles_table = generate_customer_profiles_table(n_customers, random_state = 0)
    print("Time to generate customer profiles table: {0:.2}s".format(time.time()-start_time))
    
    start_time=time.time()
    terminal_profiles_table = generate_terminal_profiles_table(n_terminals, random_state = 1)
    print("Time to generate terminal profiles table: {0:.2}s".format(time.time()-start_time))
    
    start_time=time.time()
    x_y_terminals = terminal_profiles_table[['x_terminal_id','y_terminal_id']].values.astype(float)
    customer_profiles_table['available_terminals'] = customer_profiles_table.apply(lambda x : get_list_terminals_within_radius(x, x_y_terminals=x_y_terminals, r=r), axis=1)
    # With Pandarallel
    #customer_profiles_table['available_terminals'] = customer_profiles_table.parallel_apply(lambda x : get_list_closest_terminals(x, x_y_terminals=x_y_terminals, r=r), axis=1)
    customer_profiles_table['nb_terminals']=customer_profiles_table.available_terminals.apply(len)
    print("Time to associate terminals to customers: {0:.2}s".format(time.time()-start_time))
    
    start_time=time.time()
    transactions_df=customer_profiles_table.groupby('CUSTOMER_ID').apply(lambda x : generate_transactions_table(x.iloc[0], nb_days=nb_days)).reset_index(drop=True)
    # With Pandarallel
    #transactions_df=customer_profiles_table.groupby('CUSTOMER_ID').parallel_apply(lambda x : generate_transactions_table(x.iloc[0], nb_days=nb_days)).reset_index(drop=True)
    print("Time to generate transactions: {0:.2}s".format(time.time()-start_time))
    
    # Sort transactions chronologically
    transactions_df=transactions_df.sort_values('TX_DATETIME')
    # Reset indices, starting from 0
    transactions_df.reset_index(inplace=True,drop=True)
    transactions_df.reset_index(inplace=True)
    # TRANSACTION_ID are the dataframe indices, starting from 0
    transactions_df.rename(columns = {'index':'TRANSACTION_ID'}, inplace = True)
    
    return (customer_profiles_table, terminal_profiles_table, transactions_df)
    

# %%
(customer_profiles_table, terminal_profiles_table, transactions_df)=\
    generate_dataset(n_customers = 5000, 
                     n_terminals = 10000, 
                     nb_days=183, 
                     start_date="2018-04-01", 
                     r=5)


# %%
# ═══════════════════════════════════════════════════════════════
#  S4 & S5: Organize Suç Ağı Enjeksiyonu
# ═══════════════════════════════════════════════════════════════

def inject_organized_crime_networks(transactions_df, customer_profiles_table,
                                     terminal_profiles_table, compromised_pool,
                                     nb_days, start_date_str):
    """
    Blueprint v2: S4 (Bipartite Clique) ve S5 (Terminal Hopping) enjeksiyonu.
    
    Kurallar:
    - Hijacking/Replacement: Mevcut işlemler kaçırılır, yeni satır eklenmez (S5 ısınma hariç)
    - Degree Conservation: Müşterinin günlük işlem sayısı korunur
    - Senaryo İzolasyonu: S3/S4/S5 müşterileri asla kesişmez
    
    Returns: (transactions_df, gang_profiles_df)
    """
    x_y_cust = customer_profiles_table[['x_customer_id', 'y_customer_id']].values.astype(float)
    x_y_term = terminal_profiles_table[['x_terminal_id', 'y_terminal_id']].values.astype(float)
    start_dt = datetime.datetime.strptime(start_date_str, "%Y-%m-%d")

    # Müşteri-gün indeksi: (cust_id, day) → [idx1, idx2, ...]
    print("  Müşteri-gün indeksi oluşturuluyor...")
    cust_day_idx = {}
    for (cid, day), group in transactions_df.groupby(['CUSTOMER_ID', 'TX_TIME_DAYS']):
        cust_day_idx[(int(cid), int(day))] = group.index.values

    gang_profiles_list = []
    warmup_rows = []
    rng4 = np.random.RandomState(44)
    rng5 = np.random.RandomState(55)
    gang_id_s4, gang_id_s5 = 4001, 5001
    month_starts = list(range(0, nb_days, 15))  # 30→15 gün: test periyodunda daha iyi kapsama

    # ── SENARYO 4: Organize Çete (Bipartite Clique) ──────────────
    print("\n  S4: Organize çete enjeksiyonu başlıyor...")
    s4_total = 0

    for ms in month_starts:
        me = min(ms + 30, nb_days)
        n_gangs = rng4.poisson(5)  # λ=2→5: daha çok çete/ay

        for _ in range(n_gangs):
            # 1. Anchor terminal ve çete terminalleri (<3 birim)
            anchor = int(rng4.randint(0, len(x_y_term)))
            anchor_xy = x_y_term[anchor]
            d_t = np.sqrt(np.sum((x_y_term - anchor_xy)**2, axis=1))
            nearby_t = np.where((d_t > 0) & (d_t < 5))[0]  # <3→<5: daha geniş terminal havuzu
            if len(nearby_t) < 1:
                continue
            n_t_target = min(max(2, int(rng4.lognormal(0.7, 0.4))), len(nearby_t) + 1)
            gang_terms = [anchor]
            if n_t_target > 1:
                gang_terms.extend(rng4.choice(nearby_t, min(n_t_target-1, len(nearby_t)), replace=False).tolist())

            # 2. Müşteri seçimi: anchor'a 3-8 birim, ≥%40 mesafe<5
            d_c = np.sqrt(np.sum((x_y_cust - anchor_xy)**2, axis=1))
            cands = np.where((d_c >= 3) & (d_c <= 8))[0]
            cands = np.array([c for c in cands if c not in compromised_pool])
            if len(cands) < 3:
                continue
            if (d_c[cands] < 5).sum() / len(cands) < 0.2:  # %40→%20: geometrik gerçeklikle uyumlu
                continue
            n_c = min(max(3, int(rng4.lognormal(1.8, 0.5))), len(cands))  # μ=1.5→1.8: daha büyük çeteler
            gang_custs = rng4.choice(cands, n_c, replace=False).tolist()
            compromised_pool.update(gang_custs)

            # 3. Kampanya zamanlaması
            dur = rng4.randint(2, 6)  # 1-3→2-5 gün: daha uzun kampanyalar
            c_start = rng4.randint(ms, max(ms+1, me-dur))
            c_days = [d for d in range(c_start, min(c_start+dur, nb_days))]

            # 4. Hijacking
            n_ftx, t_amt = 0, 0.0
            for day in c_days:
                att = max(1, int(len(gang_custs) * rng4.uniform(0.7, 1.0)))
                attending = rng4.choice(gang_custs, att, replace=False)
                for cid in attending:
                    ixs = cust_day_idx.get((int(cid), int(day)), np.array([]))
                    if len(ixs) == 0:
                        continue
                    n_h = min(2, max(1, len(ixs) // 2))
                    h_ixs = rng4.choice(ixs, n_h, replace=False)
                    # Fuzzy clique: %50-80 terminal alt kümesi
                    n_tu = max(1, int(len(gang_terms) * rng4.uniform(0.5, 0.8)))
                    avail_t = rng4.choice(gang_terms, n_tu, replace=False)
                    for ix in h_ixs:
                        a_new = round(float(rng4.uniform(20, 150)), 2)
                        transactions_df.at[ix, 'TERMINAL_ID'] = int(rng4.choice(avail_t))
                        transactions_df.at[ix, 'TX_AMOUNT'] = a_new
                        transactions_df.at[ix, 'TX_FRAUD'] = 1
                        transactions_df.at[ix, 'TX_FRAUD_SCENARIO'] = 4
                        transactions_df.at[ix, 'GANG_ID'] = gang_id_s4
                        transactions_df.at[ix, 'GANG_START_DAY'] = c_days[0]
                        transactions_df.at[ix, 'GANG_END_DAY'] = c_days[-1]
                        n_ftx += 1; t_amt += a_new

            # 5. Gang profili
            possible = len(gang_custs) * len(gang_terms) * len(c_days)
            gang_profiles_list.append({
                'GANG_ID': gang_id_s4, 'SCENARIO': 4,
                'N_CUSTOMERS': len(gang_custs), 'N_TERMINALS': len(gang_terms),
                'CUSTOMER_IDS': gang_custs, 'TERMINAL_IDS': gang_terms,
                'START_DAY': c_days[0] if c_days else -1,
                'END_DAY': c_days[-1] if c_days else -1,
                'N_FRAUD_TX': n_ftx, 'TOTAL_AMOUNT': round(t_amt, 2),
                'CENTER_TERMINAL': anchor,
                'EDGE_DENSITY': round(n_ftx / max(1, possible), 4),
                'AVG_HOP_DISTANCE': None,
            })
            s4_total += n_ftx
            gang_id_s4 += 1

    print(f"  S4 tamamlandı: {gang_id_s4-4001} çete, {s4_total} fraud işlem")

    # ── SENARYO 5: Kurye Ağı (Terminal Hopping) ──────────────────
    print("\n  S5: Kurye ağı enjeksiyonu başlıyor...")
    s5_total, s5_warmup_total = 0, 0
    previous_mules = set()

    for ms in month_starts:
        me = min(ms + 30, nb_days)
        n_campaigns = rng5.poisson(7)  # λ=5→7: daha çok kampanya/pencere

        for _ in range(n_campaigns):
            # 1. Katır seçimi
            n_mules = max(2, int(rng5.lognormal(1.3, 0.4)))  # μ=1.0→1.3: daha çok katır
            avail = [c for c in range(len(x_y_cust)) if c not in compromised_pool]
            if len(avail) < n_mules:
                continue
            mule_ids = []
            # %30 tekrar kullanım
            reusable = [m for m in previous_mules if m not in compromised_pool]
            if reusable and rng5.random() < 0.3:
                n_re = min(len(reusable), n_mules // 2)
                if n_re > 0:
                    mule_ids.extend(rng5.choice(reusable, n_re, replace=False).tolist())
            remaining = [c for c in avail if c not in mule_ids]
            n_new = n_mules - len(mule_ids)
            if len(remaining) < n_new:
                continue
            mule_ids.extend(rng5.choice(remaining, n_new, replace=False).tolist())
            compromised_pool.update(mule_ids)
            previous_mules.update(mule_ids)

            # 2. Kampanya zamanlaması
            warmup_n = rng5.randint(2, 4)  # 3-6→2-4: test periyodunda warmup günleri yemesin
            dur = rng5.randint(2, 5)  # 1-3→2-4 gün: daha uzun kampanyalar
            earliest = ms + warmup_n
            if earliest >= me:
                continue
            c_start = rng5.randint(earliest, max(earliest+1, me-dur))
            c_days = [d for d in range(c_start, min(c_start+dur, nb_days))]

            # 3. Hedef terminaller (her katır için kişiye özgü)
            mule_targets = {}
            total_hop = 0.0
            for mid in mule_ids:
                mxy = x_y_cust[mid]
                hop = 5 * rng5.uniform(3, 8)
                d_all = np.sqrt(np.sum((x_y_term - mxy)**2, axis=1))
                tgt_mask = (d_all >= hop*0.8) & (d_all <= hop*1.2)
                tgt_cands = np.where(tgt_mask)[0]
                if len(tgt_cands) == 0:
                    tgt_cands = np.where(d_all > hop*0.5)[0]
                if len(tgt_cands) == 0:
                    continue
                n_tgt = min(3, len(tgt_cands))
                tgts = rng5.choice(tgt_cands, n_tgt, replace=False).tolist()
                mule_targets[mid] = {'terminals': tgts, 'hop': hop, 'xy': mxy}
                total_hop += hop

            if not mule_targets:
                continue

            # 4. Gradual Infiltration (ısınma — YENİ SATIRLAR)
            for mid, info in mule_targets.items():
                mxy = info['xy']
                d_all = np.sqrt(np.sum((x_y_term - mxy)**2, axis=1))
                # Gün -(3-5): mesafe 10-20 arası terminal
                w_day_far = c_start - rng5.randint(max(1, warmup_n-1), warmup_n+1)
                if 0 <= w_day_far < nb_days:
                    band = np.where((d_all >= 10) & (d_all <= 20))[0]
                    if len(band) > 0:
                        w_time = max(1, min(86399, int(rng5.normal(43200, 20000))))
                        warmup_rows.append({
                            'TX_TIME_SECONDS': w_time + w_day_far*86400,
                            'TX_TIME_DAYS': w_day_far,
                            'CUSTOMER_ID': mid,
                            'TERMINAL_ID': int(rng5.choice(band)),
                            'TX_AMOUNT': round(float(rng5.uniform(5, 25)), 2),
                            'TX_DATETIME': start_dt + datetime.timedelta(seconds=w_time + w_day_far*86400),
                            'TX_FRAUD': 0, 'TX_FRAUD_SCENARIO': 5,
                            'GANG_ID': gang_id_s5,
                            'GANG_START_DAY': c_days[0], 'GANG_END_DAY': c_days[-1],
                        })
                        s5_warmup_total += 1
                # Gün -(1-2): mesafe 20-30 arası terminal
                w_day_close = c_start - rng5.randint(1, 3)
                if 0 <= w_day_close < nb_days and w_day_close != w_day_far:
                    band = np.where((d_all >= 20) & (d_all <= 30))[0]
                    if len(band) > 0:
                        w_time = max(1, min(86399, int(rng5.normal(43200, 20000))))
                        warmup_rows.append({
                            'TX_TIME_SECONDS': w_time + w_day_close*86400,
                            'TX_TIME_DAYS': w_day_close,
                            'CUSTOMER_ID': mid,
                            'TERMINAL_ID': int(rng5.choice(band)),
                            'TX_AMOUNT': round(float(rng5.uniform(10, 30)), 2),
                            'TX_DATETIME': start_dt + datetime.timedelta(seconds=w_time + w_day_close*86400),
                            'TX_FRAUD': 0, 'TX_FRAUD_SCENARIO': 5,
                            'GANG_ID': gang_id_s5,
                            'GANG_START_DAY': c_days[0], 'GANG_END_DAY': c_days[-1],
                        })
                        s5_warmup_total += 1

            # 5. Fraud Hijacking (kampanya günleri)
            n_ftx, t_amt = 0, 0.0
            camp_terms = set()
            for day in c_days:
                for mid in mule_ids:
                    if mid not in mule_targets:
                        continue
                    tgts = mule_targets[mid]['terminals']
                    ixs = cust_day_idx.get((int(mid), int(day)), np.array([]))
                    if len(ixs) == 0:
                        continue
                    n_h = min(2, max(1, len(ixs) // 2))
                    h_ixs = rng5.choice(ixs, n_h, replace=False)
                    for ix in h_ixs:
                        t_new = int(rng5.choice(tgts))
                        a_new = round(float(rng5.uniform(80, 210)), 2)
                        # Temporal jitter: 1-8 saat
                        jitter = int(rng5.uniform(3600, 28800))
                        orig_sec = int(transactions_df.at[ix, 'TX_TIME_SECONDS'])
                        day_off = day * 86400
                        new_in_day = max(1, min(86399, (orig_sec - day_off + jitter) % 86400))
                        new_sec = day_off + new_in_day
                        transactions_df.at[ix, 'TERMINAL_ID'] = t_new
                        transactions_df.at[ix, 'TX_AMOUNT'] = a_new
                        transactions_df.at[ix, 'TX_TIME_SECONDS'] = new_sec
                        transactions_df.at[ix, 'TX_DATETIME'] = start_dt + datetime.timedelta(seconds=new_sec)
                        transactions_df.at[ix, 'TX_FRAUD'] = 1
                        transactions_df.at[ix, 'TX_FRAUD_SCENARIO'] = 5
                        transactions_df.at[ix, 'GANG_ID'] = gang_id_s5
                        transactions_df.at[ix, 'GANG_START_DAY'] = c_days[0]
                        transactions_df.at[ix, 'GANG_END_DAY'] = c_days[-1]
                        camp_terms.add(t_new)
                        n_ftx += 1; t_amt += a_new

            # 6. Gang profili
            all_t = list(camp_terms)
            gang_profiles_list.append({
                'GANG_ID': gang_id_s5, 'SCENARIO': 5,
                'N_CUSTOMERS': len(mule_ids), 'N_TERMINALS': len(all_t),
                'CUSTOMER_IDS': mule_ids, 'TERMINAL_IDS': all_t,
                'START_DAY': c_days[0] if c_days else -1,
                'END_DAY': c_days[-1] if c_days else -1,
                'N_FRAUD_TX': n_ftx, 'TOTAL_AMOUNT': round(t_amt, 2),
                'CENTER_TERMINAL': all_t[0] if all_t else -1,
                'EDGE_DENSITY': None,
                'AVG_HOP_DISTANCE': round(total_hop/max(1,len(mule_targets)), 2),
            })
            s5_total += n_ftx
            gang_id_s5 += 1

    print(f"  S5 tamamlandı: {gang_id_s5-5001} kampanya, {s5_total} fraud, {s5_warmup_total} ısınma işlemi")

    # ── Warmup satırlarını ekle ──
    if warmup_rows:
        warmup_df = pd.DataFrame(warmup_rows)
        transactions_df = pd.concat([transactions_df, warmup_df], ignore_index=True)
        transactions_df.sort_values('TX_TIME_SECONDS', inplace=True)
        transactions_df.reset_index(drop=True, inplace=True)
        transactions_df['TRANSACTION_ID'] = transactions_df.index

    gang_profiles = pd.DataFrame(gang_profiles_list) if gang_profiles_list else pd.DataFrame()
    return transactions_df, gang_profiles


# %%
# ═══════════════════════════════════════════════════════════════
#  Ana Fraud Enjeksiyon Fonksiyonu (S1-S5)
# ═══════════════════════════════════════════════════════════════

def add_frauds_v2(customer_profiles_table, terminal_profiles_table,
                  transactions_df, nb_days, start_date_str="2018-04-01"):
    """
    Blueprint v2 uyumlu fraud enjeksiyonu. S1-S3 orijinal mantık + S4-S5 organize suç.
    
    Yürütme Sırası: S1 → S2 → S3 → S4 → S5
    Senaryo İzolasyonu: S3 ↔ S4 ↔ S5 müşterileri kesişmez
    """
    print("\n" + "="*60)
    print("  FRAUD ENJEKSİYONU BAŞLIYOR (add_frauds_v2)")
    print("="*60)

    # Metadata sütunlarını başlat
    transactions_df['TX_FRAUD'] = 0
    transactions_df['TX_FRAUD_SCENARIO'] = 0
    transactions_df['GANG_ID'] = -1
    transactions_df['GANG_START_DAY'] = -1
    transactions_df['GANG_END_DAY'] = -1

    # ── S1: Limit Aşımı ──
    transactions_df.loc[transactions_df.TX_AMOUNT>220, 'TX_FRAUD'] = 1
    transactions_df.loc[transactions_df.TX_AMOUNT>220, 'TX_FRAUD_SCENARIO'] = 1
    nb_s1 = transactions_df.TX_FRAUD.sum()
    print(f"\n  S1 (Yüksek Tutar):        {nb_s1:>6,} fraud işlem")

    # ── S2: Ele Geçirilmiş Terminal ──
    for day in range(transactions_df.TX_TIME_DAYS.max()):
        comp_terms = terminal_profiles_table.TERMINAL_ID.sample(n=2, random_state=day)
        mask = ((transactions_df.TX_TIME_DAYS>=day) &
                (transactions_df.TX_TIME_DAYS<day+28) &
                (transactions_df.TERMINAL_ID.isin(comp_terms)))
        transactions_df.loc[mask, 'TX_FRAUD'] = 1
        transactions_df.loc[mask, 'TX_FRAUD_SCENARIO'] = 2
    nb_s2 = transactions_df.TX_FRAUD.sum() - nb_s1
    print(f"  S2 (Compromised Terminal): {nb_s2:>6,} fraud işlem")

    # ── S3: Ele Geçirilmiş Hesap ──
    compromised_pool = set()
    for day in range(transactions_df.TX_TIME_DAYS.max()):
        comp_custs = customer_profiles_table.CUSTOMER_ID.sample(n=3, random_state=day).values
        compromised_pool.update(comp_custs.tolist())
        mask = ((transactions_df.TX_TIME_DAYS>=day) &
                (transactions_df.TX_TIME_DAYS<day+14) &
                (transactions_df.CUSTOMER_ID.isin(comp_custs)))
        comp_txs = transactions_df[mask]
        nb_comp = len(comp_txs)
        if nb_comp > 0:
            random.seed(day)
            fraud_ixs = random.sample(list(comp_txs.index.values), k=int(nb_comp/3))
            transactions_df.loc[fraud_ixs, 'TX_AMOUNT'] = transactions_df.loc[fraud_ixs, 'TX_AMOUNT'] * 5
            transactions_df.loc[fraud_ixs, 'TX_FRAUD'] = 1
            transactions_df.loc[fraud_ixs, 'TX_FRAUD_SCENARIO'] = 3
    nb_s3 = transactions_df.TX_FRAUD.sum() - nb_s2 - nb_s1
    print(f"  S3 (Hesap Çalma):          {nb_s3:>6,} fraud işlem")
    print(f"  S3 compromised müşteri:    {len(compromised_pool):>6,} (izolasyon havuzu)")

    # ── S4 & S5: Organize Suç Ağları ──
    transactions_df, gang_profiles = inject_organized_crime_networks(
        transactions_df, customer_profiles_table, terminal_profiles_table,
        compromised_pool, nb_days, start_date_str
    )

    # Özet
    nb_s4 = (transactions_df.TX_FRAUD_SCENARIO == 4).sum()
    nb_s5_fraud = ((transactions_df.TX_FRAUD_SCENARIO == 5) & (transactions_df.TX_FRAUD == 1)).sum()
    nb_s5_warmup = ((transactions_df.TX_FRAUD_SCENARIO == 5) & (transactions_df.TX_FRAUD == 0)).sum()
    total_fraud = transactions_df.TX_FRAUD.sum()
    total_tx = len(transactions_df)

    print(f"\n  S4 (Organize Çete):        {nb_s4:>6,} fraud işlem")
    print(f"  S5 (Kurye Ağı):            {nb_s5_fraud:>6,} fraud + {nb_s5_warmup} ısınma")
    print(f"\n  {'='*45}")
    print(f"  TOPLAM FRAUD: {total_fraud:,} / {total_tx:,} ({total_fraud/total_tx*100:.2f}%)")
    print(f"  Çete profili: {len(gang_profiles)} ağ")
    print(f"  {'='*45}")

    return transactions_df, gang_profiles


# %%
# ═══════════════════════════════════════════════════════════════
#  Simülasyon Sonrası Sağlık Kontrolleri
# ═══════════════════════════════════════════════════════════════

def run_simulation_health_checks(transactions_df, gang_profiles):
    """Blueprint v2: Simülasyon çıktısının tutarlılığını doğrular."""
    print("\n" + "="*60)
    print("  SAĞLIK KONTROLLERİ")
    print("="*60)
    errors = []

    # 1. Metadata sütunları var mı?
    for col in ['TX_FRAUD', 'TX_FRAUD_SCENARIO', 'GANG_ID', 'GANG_START_DAY', 'GANG_END_DAY']:
        if col not in transactions_df.columns:
            errors.append(f"  ❌ Eksik sütun: {col}")

    # 2. NaN kontrolü
    if transactions_df['GANG_ID'].isna().sum() > 0:
        errors.append("  ❌ GANG_ID sütununda NaN var")

    # 3. Etiket tutarlılığı: TX_FRAUD=0 → TX_FRAUD_SCENARIO sadece 0 veya 5
    non_fraud = transactions_df[transactions_df.TX_FRAUD == 0]
    invalid_scenarios = set(non_fraud.TX_FRAUD_SCENARIO.unique()) - {0, 5}
    if invalid_scenarios:
        errors.append(f"  ❌ TX_FRAUD=0 olan satırlarda geçersiz senaryo: {invalid_scenarios}")

    # 4. TX_FRAUD=1 → TX_FRAUD_SCENARIO 1-5 arası
    fraud = transactions_df[transactions_df.TX_FRAUD == 1]
    if not fraud.TX_FRAUD_SCENARIO.isin([1,2,3,4,5]).all():
        errors.append("  ❌ TX_FRAUD=1 olan satırlarda geçersiz senaryo")

    # 5. Senaryo izolasyonu: S3 ↔ S4 ↔ S5 müşterileri kesişmemeli
    s3_c = set(transactions_df[transactions_df.TX_FRAUD_SCENARIO==3].CUSTOMER_ID)
    s4_c = set(transactions_df[transactions_df.TX_FRAUD_SCENARIO==4].CUSTOMER_ID)
    s5_c = set(transactions_df[transactions_df.TX_FRAUD_SCENARIO==5].CUSTOMER_ID)
    if s3_c & s4_c:
        errors.append(f"  ❌ S3-S4 müşteri kesişimi: {len(s3_c & s4_c)} müşteri")
    if s3_c & s5_c:
        errors.append(f"  ❌ S3-S5 müşteri kesişimi: {len(s3_c & s5_c)} müşteri")
    if s4_c & s5_c:
        errors.append(f"  ❌ S4-S5 müşteri kesişimi: {len(s4_c & s5_c)} müşteri")

    # 6. S4 tutar kontrolü: hepsi < 220 olmalı
    s4_txs = transactions_df[transactions_df.TX_FRAUD_SCENARIO == 4]
    if len(s4_txs) > 0 and s4_txs.TX_AMOUNT.max() >= 220:
        errors.append(f"  ❌ S4 tutarı ≥ 220: max={s4_txs.TX_AMOUNT.max()}")

    # 7. S5 ısınma etiketleri
    s5_warmup = transactions_df[(transactions_df.TX_FRAUD_SCENARIO==5) & (transactions_df.TX_FRAUD==0)]
    if len(s5_warmup) == 0 and len(s5_c) > 0:
        errors.append("  ⚠️ S5 ısınma işlemi bulunamadı")

    # 8. gang_profiles kontrolü
    if gang_profiles is not None and len(gang_profiles) > 0:
        required_cols = {'GANG_ID','SCENARIO','CUSTOMER_IDS','TERMINAL_IDS','START_DAY','END_DAY','N_FRAUD_TX'}
        missing = required_cols - set(gang_profiles.columns)
        if missing:
            errors.append(f"  ❌ gang_profiles eksik sütun: {missing}")

    # Sonuç
    if errors:
        for e in errors:
            print(e)
        print(f"\n  ⚠️ {len(errors)} sorun bulundu!")
    else:
        print("  ✅ Tüm kontroller başarılı!")

    # Fraud oranı raporu
    total = len(transactions_df)
    print(f"\n  Fraud Dağılımı:")
    for s in range(1, 6):
        n = (transactions_df.TX_FRAUD_SCENARIO == s).sum()
        n_f = ((transactions_df.TX_FRAUD_SCENARIO == s) & (transactions_df.TX_FRAUD == 1)).sum()
        if n > 0:
            print(f"    S{s}: {n_f:>6,} fraud / {n:>6,} toplam ({n_f/total*100:.3f}%)")

    print("="*60 + "\n")
    return len(errors) == 0


# %%
# ═══════════════════════════════════════════════════════════════
#  ANA ÇALIŞTIRMA
# ═══════════════════════════════════════════════════════════════

transactions_df, gang_profiles = add_frauds_v2(
    customer_profiles_table, terminal_profiles_table, transactions_df,
    nb_days=183, start_date_str="2018-04-01"
)

# Sağlık kontrolleri
run_simulation_health_checks(transactions_df, gang_profiles)

# %%
# Veri kaydetme
DIR_OUTPUT = "../data/raw/"

if not os.path.exists(DIR_OUTPUT):
    os.makedirs(DIR_OUTPUT)

start_date = datetime.datetime.strptime("2018-04-01", "%Y-%m-%d")

for day in range(transactions_df.TX_TIME_DAYS.max()+1):

    transactions_day = transactions_df[transactions_df.TX_TIME_DAYS==day].sort_values('TX_TIME_SECONDS')

    date = start_date + datetime.timedelta(days=day)
    filename_output = date.strftime("%Y-%m-%d")+'.pkl'

    # Protocol=4 required for Google Colab
    transactions_day.to_pickle(DIR_OUTPUT+filename_output, protocol=4)

# Gang profilleri kaydet
if gang_profiles is not None and len(gang_profiles) > 0:
    gang_profiles.to_pickle(DIR_OUTPUT + "gang_profiles.pkl", protocol=4)
    print(f"Gang profilleri kaydedildi: {len(gang_profiles)} ağ → {DIR_OUTPUT}gang_profiles.pkl")

print("\nSimülasyon tamamlandı!")
