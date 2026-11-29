// Pure policy: no provider calls, persistence, model selection or account changes.
export function evaluateAllowance({accountId, relevantWindows, observations, now, previous=null, explicitMode='quality', maxAgeMs=300000}={}) {
  if(typeof accountId!=='string'||!accountId||!Array.isArray(relevantWindows)||!relevantWindows.length
    ||new Set(relevantWindows).size!==relevantWindows.length||relevantWindows.some(x=>typeof x!=='string'||!x)
    ||!Array.isArray(observations)||!Number.isFinite(now)||!Number.isFinite(maxAgeMs)||maxAgeMs<=0
    ||!['quality','efficiency'].includes(explicitMode)) throw new TypeError('Invalid routing evidence');
  const ids=[...relevantWindows].sort();
  const prior=previous?.accountId===accountId?previous:null;
  const windows=ids.map(id=>{
    const rows=observations.filter(o=>o&&o.accountId===accountId&&o.windowId===id);
    const row=rows.length===1?rows[0]:null;
    if(!row||typeof row.usedPercent!=='number'||!Number.isFinite(row.usedPercent)||!Number.isFinite(row.observedAt)
      ||row.observedAt>now||now-row.observedAt>maxAgeMs) return {id,remaining:null,observedAt:null};
    return {id,remaining:Math.max(0,Math.min(100,100-row.usedPercent)),observedAt:row.observedAt};
  });
  const known=windows.filter(w=>w.remaining!==null);
  const complete=known.length===windows.length;
  const exhausted=known.some(w=>w.remaining===0);
  const low=known.some(w=>w.remaining<15);
  let conserving=prior?.conserving===true, recovery=null, reason=complete?'quality_default':'usage_unknown';
  if(low){conserving=true;reason=exhausted?'window_exhausted':'below_15';}
  else if(conserving){
    reason=complete?'conservation_retained':'usage_unknown';
    if(complete&&windows.every(w=>w.remaining>=20)){
      const earliest=Math.min(...windows.map(w=>w.observedAt));
      const last=prior?.recovery;
      const validLast=last&&JSON.stringify(last.ids)===JSON.stringify(ids)&&last.samples
        &&windows.every(w=>Number.isFinite(last.samples[w.id])&&last.samples[w.id]<=w.observedAt);
      if(validLast&&windows.every(w=>w.observedAt>=last.samples[w.id]+60000)){
        conserving=false;reason='recovery_confirmed';
      }
      else{recovery=validLast?last:{ids,at:earliest,samples:Object.fromEntries(windows.map(w=>[w.id,w.observedAt]))};reason='recovery_pending';}
    }
  }
  const mode=explicitMode==='efficiency'||conserving?'efficiency':'quality';
  return {accountId,mode,conserving,recovery,windows,reason,
    dispatch:exhausted?'hold':complete?'eligible_subject_to_task_gates':'hold_new_model_batch',
    finalGate:'verified_gpt6_and_required_tests',workerConcurrencyDefault:mode==='efficiency'?1:null};
}
