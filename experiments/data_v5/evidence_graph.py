#!/usr/bin/env python3
"""Evidence graph: primitive provenance plus actual, auditable model ablations.

Inputs are grouped into path/chart/volume/market/retrieval/regime. Support or
refutation is not a natural-language causal claim. It is evaluated via a pair
of matched models and local conditional interventions.
"""
from __future__ import annotations
from dataclasses import dataclass

EVIDENCE_GROUPS={
 'price_path':['ret_1','overnight','intraday','range','close_loc'],
 'volume_turnover':['vol_ratio20','amt_ratio20'],
 'chart_geometry':['open','high','low','close'],
 'market_environment':['mkt_ret_1','mkt_ret_5','mkt_vol_20','cs_up_frac','cs_limitup_frac','cs_limitdn_frac'],
 'history_regime':['hist_days','resumption_day','board_chinext','board_szmain','board_star','st_known'],
 'volatility_position':['volatility_20','ma20_ratio','pos20','pos60','one_up','one_dn'],
 'retrieval':['shape_distance','neighbor_pmf','ess','novelty'],
}

@dataclass
class EvidenceNode:
    group:str
    primitive:str
    source_columns:list[str]
    origin:str
    max_source_date:str
    quality:str='observed'
    note:str='historical predicate, not a claim about investor identity'

def primitive_evidence(origin,max_source_date):
    if max_source_date>origin:raise ValueError('evidence is later than prediction origin')
    return [EvidenceNode(g,g,cols,origin,max_source_date) for g,cols in EVIDENCE_GROUPS.items()]

def counterfactual_effects(full_values,ablated_values,groups,metric):
    """Finite frozen-model intervention effects, not economic causal effects."""
    base=metric(full_values);out={}
    for g in groups:
        if g not in ablated_values:raise KeyError(f'missing ablation {g}')
        out[g]={'baseline_metric':float(base),'ablated_metric':float(metric(ablated_values[g])),'definition':'ablated_metric - full_metric; direction must be interpreted using the metric'}
    return out

def incremental_gain(full_metric,ablated_metric,lower_is_better=True):
    return float(full_metric-ablated_metric) if lower_is_better else float(ablated_metric-full_metric)

def evidence_report(groups,outcomes):
    result={}
    for g in groups:
        o=outcomes.get(g,{})
        quality=o.get('quality','unknown')
        if quality!='observed' or o.get('incremental_gain') is None:state='UNKNOWN'
        elif o['incremental_gain']>0:state='SUPPORT'
        else:state='REFUTE'
        result[g]={'state':state,'incremental_gain':o.get('incremental_gain'),'quality':quality,'meaning':'conditional predictive evidence only; not economic causality'}
    result['investor_identity']={'state':'UNKNOWN','quality':'not_observable','reason':'no order book, account holdings, order-flow identity or sealed orders'}
    return result
