import pandas as pd
import yfinance as yf
import numpy as np
import time
import os

def run_data_update():
    print(f"--- Starting data update process at {time.ctime()} ---")

    # 1. Load 'vol_df_2.csv' 
    try:
        df = pd.read_csv('vol_df_2.csv')
        df.dropna(subset=['Ticker', 'Volatility', 'Risk Quantile'], inplace=True)
        print(f"Loaded and cleaned {len(df)} tickers from 'vol_df_2.csv'.")
    except FileNotFoundError:
        print("--- FATAL ERROR: 'vol_df_2.csv' not found. Cannot proceed. ---")
        return

    # 2. Fetch Data for .NS Tickers 
    tickers_to_process = df['Ticker'].tolist()
    print(f"Processing {len(tickers_to_process)} tickers from yfinance...")
    new_investment_data = []
    
    for i, ticker_symbol in enumerate(tickers_to_process):
        info = None
        try:
            ticker = yf.Ticker(ticker_symbol)
            info = ticker.info
        except Exception: pass 
        if info and 'symbol' in info:
            data_point = {
                'Ticker': ticker_symbol, 'Name': info.get('shortName', None),
                'PE_Ratio': info.get('trailingPE', None), 'DividendYield': info.get('dividendYield', None),
                'ExpenseRatio': info.get('expenseRatio', None), 'Beta': info.get('beta', None)
            }
        else:
            data_point = {
                'Ticker': ticker_symbol, 'Name': None, 'PE_Ratio': None, 'DividendYield': None,
                'ExpenseRatio': None, 'Beta': None
            }
        new_investment_data.append(data_point)
        time.sleep(0.5)
    
    enhanced_df = pd.DataFrame(new_investment_data)
    final_ns_database = pd.merge(df, enhanced_df, on='Ticker', how='left')
    print("Finished processing yfinance data.")

    print("Hardcoding essential Bond, REIT, and Commodity ETFs")
    new_etfs = [
        {'Ticker': 'AGG', 'Volatility': 0.005, 'Asset Class': 'Bond', 'Sub-Class': 'US Aggregate', 'Risk Quantile': 'Low', 'Name': 'iShares Core U.S. Aggregate Bond ETF', 'PE_Ratio': np.nan, 'DividendYield': 0.028, 'ExpenseRatio': 0.0003, 'Beta': 0.05},
        {'Ticker': 'BND', 'Volatility': 0.005, 'Asset Class': 'Bond', 'Sub-Class': 'US Total Market', 'Risk Quantile': 'Low', 'Name': 'Vanguard Total Bond Market ETF', 'PE_Ratio': np.nan, 'DividendYield': 0.029, 'ExpenseRatio': 0.0003, 'Beta': 0.05},
        {'Ticker': 'VNQ', 'Volatility': 0.018, 'Asset Class': 'REIT', 'Sub-Class': 'US Real Estate', 'Risk Quantile': 'Medium', 'Name': 'Vanguard Real Estate ETF', 'PE_Ratio': 35.0, 'DividendYield': 0.041, 'ExpenseRatio': 0.0012, 'Beta': 0.9},
        {'Ticker': 'SCHH', 'Volatility': 0.018, 'Asset Class': 'REIT', 'Sub-Class': 'US REIT', 'Risk Quantile': 'Medium', 'Name': 'Schwab U.S. REIT ETF', 'PE_Ratio': 34.0, 'DividendYield': 0.040, 'ExpenseRatio': 0.0007, 'Beta': 0.88},
        {'Ticker': 'GLD', 'Volatility': 0.012, 'Asset Class': 'Commodity', 'Sub-Class': 'Gold', 'Risk Quantile': 'Medium', 'Name': 'SPDR Gold Shares', 'PE_Ratio': np.nan, 'DividendYield': 0.0, 'ExpenseRatio': 0.0040, 'Beta': 0.1},
        {'Ticker': 'SLV', 'Volatility': 0.019, 'Asset Class': 'Commodity', 'Sub-Class': 'Silver', 'Risk Quantile': 'High', 'Name': 'iShares Silver Trust', 'PE_Ratio': np.nan, 'DividendYield': 0.0, 'ExpenseRatio': 0.0050, 'Beta': 0.3}
    ]
    df_new = pd.DataFrame(new_etfs)
    final_database = pd.concat([final_ns_database, df_new], ignore_index=True)
    print("Added essential ETFs.")

    print("Cleaning final database...")
    investment_db = final_database.copy()
    investment_db.replace([np.inf, -np.inf], np.nan, inplace=True)
    investment_db['PE_Ratio'] = pd.to_numeric(investment_db['PE_Ratio'], errors='coerce').fillna(999)
    investment_db['DividendYield'] = pd.to_numeric(investment_db['DividendYield'], errors='coerce').fillna(0)
    investment_db['Beta'] = pd.to_numeric(investment_db['Beta'], errors='coerce').fillna(1.0)
    if 'SharpeRatio_3Y' in investment_db.columns:
        investment_db = investment_db.drop(columns=['SharpeRatio_3Y'])
    investment_db['ExpenseRatio'] = pd.to_numeric(investment_db['ExpenseRatio'], errors='coerce')
    fund_mask = investment_db['Asset Class'].isin(['Commodity', 'Mutual Fund', 'Bond', 'REIT'])
    investment_db.loc[~fund_mask, 'ExpenseRatio'] = investment_db.loc[~fund_mask, 'ExpenseRatio'].fillna(0)
    investment_db.loc[fund_mask, 'ExpenseRatio'] = investment_db.loc[fund_mask, 'ExpenseRatio'].fillna(99)
    investment_db['Volatility'] = pd.to_numeric(investment_db['Volatility'], errors='coerce').fillna(99)
    print("Data cleaning complete.")

    # Overwrite the Old File 
    investment_db.to_csv('CLEANED_investment_database.csv', index=False)
    print(f"--- SUCCESS: 'CLEANED_investment_database.csv' has been updated at {time.ctime()} ---")

if __name__ == "__main__":
    run_data_update()
