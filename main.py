import pandas as pd
import numpy as np
import joblib
import json
from flask import Flask, request, jsonify
try:
    model = joblib.load('ai_strategy_model.pkl')
    scaler = joblib.load('data_scaler.pkl')
    
    print("Loading and cleaning investment database...")
    investment_db = pd.read_csv('CLEANED_investment_database.csv')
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
    
    print("API assets loaded successfully.")
    
except FileNotFoundError as e:
    print("Fatal error")
    interpreter, scaler, investment_db = None, None, None
    
def get_ticker_selection(ai_allocation, user_goal, database, num_tickers=5):
    final_portfolio = []
    stock_alloc = ai_allocation.get('Stocks', 0)
    if stock_alloc > 0:
        base_stock_db = database[database['Asset Class'] == 'Equity/ETF'].copy()
        if user_goal == 2: # Income
            stock_db = base_stock_db[(base_stock_db['PE_Ratio'] > 0) & (base_stock_db['PE_Ratio'] < 100) & (base_stock_db['DividendYield'] > 0.01)]
            stock_db = stock_db.sort_values(by='DividendYield', ascending=False)
        elif user_goal == 1: # Preservation
            stock_db = base_stock_db[(base_stock_db['Beta'] < 1.0) & (base_stock_db['DividendYield'] > 0)]
            stock_db = stock_db.sort_values(by='Volatility', ascending=True)
        else: # Growth
            stock_db = base_stock_db[(base_stock_db['PE_Ratio'] > 0) & (base_stock_db['PE_Ratio'] < 100) & (base_stock_db['Beta'] > 1.0)]
            stock_db = stock_db.sort_values(by='Volatility', ascending=False)
        if len(stock_db) < num_tickers: # Fallback
            if user_goal == 1: stock_db = base_stock_db.sort_values(by='Beta', ascending=True)
            else: stock_db = base_stock_db.sort_values(by='Beta', ascending=False)
        selected_stocks = stock_db['Ticker'].head(num_tickers).tolist()
        final_portfolio.append({'Asset': 'Stocks', 'Allocation': stock_alloc, 'Tickers': selected_stocks})
    fund_assets = ['Bonds', 'REITs', 'Commodities']
    class_map = {'Bonds': 'Bond', 'REITs': 'REIT', 'Commodities': 'Commodity'}
    for asset_name in fund_assets:
        allocation = ai_allocation.get(asset_name, 0)
        if allocation > 0:
            csv_class_name = class_map[asset_name]
            fund_db = database[database['Asset Class'] == csv_class_name].copy()
            fund_db = fund_db.sort_values(by='ExpenseRatio', ascending=True)
            selected_fund = fund_db['Ticker'].head(1).tolist()
            final_portfolio.append({'Asset': asset_name, 'Allocation': allocation, 'Tickers': selected_fund})
    return final_portfolio

app = Flask(__name__)

@app.route("/recommend", methods=["POST"])
def get_recommendation():
    if not all([model, scaler, investment_db is not None]):
        return jsonify({"error": "API is not ready. Missing models or data."}), 500

    profile = request.get_json()
    if not profile:
        return jsonify({"error": "No input JSON provided."}), 400

    try:
        input_features = ['Age', 'RiskScore', 'InvestmentHorizon', 'FinancialGoal', 
                          'FinancialCondition', 'AnnualIncome', 'TotalNetWorth', 
                          'Dependents', 'InvestmentKnowledge']
        user_df = pd.DataFrame([profile])
        user_scaled = scaler.transform(user_df[input_features])
        
        ai_prediction = model.predict(user_scaled)

        asset_classes = ['Stocks', 'Bonds', 'REITs', 'Commodities']
        ai_allocation = {asset: float(ai_prediction[0][i]) for i, asset in enumerate(asset_classes)}

        final_recommendation = get_ticker_selection(
            ai_allocation, profile['FinancialGoal'], investment_db
        )
        return jsonify({
            "user_profile": profile,
            "ai_strategy": ai_allocation,
            "final_recommendation": final_recommendation
        })
    except Exception as e:
        return jsonify({"error": f"An internal error occurred: {str(e)}"}), 500
