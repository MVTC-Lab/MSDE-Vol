"""Verify that forecast queries belong to the requested registered roles."""


def queries_role(plan,h,inputs,allowed):
    legal={(a,int(i)) for co in plan['horizons'][h]['cohorts'] for role in allowed
           for a,ix in co[role+'_indices'].items() for i in ix}
    clean=[]
    for q in inputs:
        index=q['row_index']
        if isinstance(index,bool) or int(index)!=index or (q['asset'],int(index)) not in legal:
            raise ValueError('query outside allowed original role')
        clean.append(dict(asset=q['asset'],row_index=int(index)))
    return clean
