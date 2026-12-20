import test from 'node:test';
import assert from 'node:assert/strict';
import {evaluateAllowance} from './allowance.mjs';
const now=1000000;
const row=(usedPercent,windowId='weekly',observedAt=now,accountId='A')=>({usedPercent,windowId,observedAt,accountId});
const run=(observations,extra={})=>evaluateAllowance({accountId:'A',relevantWindows:['weekly'],now,observations,...extra});
const low=()=>run([row(90)]);
test('ample capacity uses quality',()=>assert.equal(run([row(40)]).mode,'quality'));
test('exactly15 does not enter',()=>assert.equal(run([row(85)]).mode,'quality'));
test('below15 enters',()=>assert.equal(run([row(85.01)]).mode,'efficiency'));
test('used is not remaining',()=>assert.equal(run([row(10)]).windows[0].remaining,90));
test('tightest relevant window controls',()=>assert.equal(run([row(40),row(95,'short')],{relevantWindows:['weekly','short']}).mode,'efficiency'));
test('missing means unknown and holds new batches',()=>{
  const r=run([]);assert.equal(r.windows[0].remaining,null);assert.equal(r.dispatch,'hold_new_model_batch');
});
test('known low plus unknown conserves and holds',()=>{
  const r=run([row(90)],{relevantWindows:['weekly','short']});assert.equal(r.mode,'efficiency');assert.equal(r.dispatch,'hold_new_model_batch');
});
test('wrong account rejected',()=>assert.equal(run([row(10,'weekly',now,'B')]).dispatch,'hold_new_model_batch'));
test('stale rejected',()=>assert.equal(run([row(10,'weekly',now-300001)]).dispatch,'hold_new_model_batch'));
test('future rejected',()=>assert.equal(run([row(10,'weekly',now+1)]).dispatch,'hold_new_model_batch'));
test('null NaN infinite string unknown',()=>{for(const n of [null,NaN,Infinity,'10'])assert.equal(run([row(n)]).windows[0].remaining,null);});
test('duplicate evidence rejected',()=>assert.equal(run([row(40),row(40)]).dispatch,'hold_new_model_batch'));
test('zero holds',()=>assert.equal(run([row(100)]).dispatch,'hold'));
test('remaining clamped',()=>{assert.equal(run([row(110)]).windows[0].remaining,0);assert.equal(run([row(-1)]).windows[0].remaining,100);});
test('15 does not exit conservation',()=>assert.equal(run([row(85)],{previous:low()}).mode,'efficiency'));
test('one recovered snapshot cannot exit',()=>assert.equal(run([row(70)],{previous:low()}).reason,'recovery_pending'));
test('two complete distinct observations60s apart exit',()=>{
  const first=run([row(70)],{previous:low()});
  const next=run([row(70,'weekly',now+60000)],{previous:first,now:now+60000});
  assert.equal(next.mode,'quality');assert.equal(next.reason,'recovery_confirmed');
});
test('same observation reused cannot prove recovery',()=>{
  const first=run([row(70)],{previous:low()});assert.equal(run([row(70)],{previous:first,now:now+60000}).mode,'efficiency');
});
test('unknown clears pending recovery but conserves',()=>{
  const first=run([row(70)],{previous:low()});const r=run([],{previous:first});
  assert.equal(r.recovery,null);assert.equal(r.mode,'efficiency');
});
test('below20 cancels recovery',()=>{
  const first=run([row(70)],{previous:low()});assert.equal(run([row(81)],{previous:first}).recovery,null);
});
test('changing window IDs requires new recovery pair',()=>{
  const first=run([row(70)],{previous:low()});
  const r=run([row(70,'weekly',now+60000),row(60,'short',now+60000)],{previous:first,now:now+60000,relevantWindows:['weekly','short']});
  assert.equal(r.mode,'efficiency');assert.equal(r.reason,'recovery_pending');
});
test('cannot inherit other account state',()=>assert.equal(run([row(40)],{previous:{...low(),accountId:'B'}}).mode,'quality'));
test('explicit efficiency persists after recovery',()=>{
  const first=run([row(70)],{previous:low(),explicitMode:'efficiency'});
  const next=run([row(70,'weekly',now+60000)],{previous:first,now:now+60000,explicitMode:'efficiency'});
  assert.equal(next.mode,'efficiency');assert.equal(next.conserving,false);
});
test('both modes retain identical final gate',()=>assert.equal(run([row(40)]).finalGate,run([row(90)]).finalGate));
test('invalid context rejected',()=>{
  assert.throws(()=>run([],{relevantWindows:[]}),TypeError);
  assert.throws(()=>run([],{relevantWindows:['weekly','weekly']}),TypeError);
  assert.throws(()=>run([],{explicitMode:'cheap'}),TypeError);
});
test('staggered unchanged windows cannot confirm recovery at the same time',()=>{
  const ctx={accountId:'A',relevantWindows:['weekly','short'],now:100000};
  const previous={accountId:'A',conserving:true};
  const first=evaluateAllowance({...ctx,previous,observations:[row(70,'weekly',0),row(60,'short',100000)]});
  const second=evaluateAllowance({...ctx,previous:first,observations:[row(70,'weekly',60000),row(60,'short',100000)]});
  assert.equal(second.reason,'recovery_pending');
  const third=evaluateAllowance({...ctx,now:160000,previous:second,observations:[row(70,'weekly',60000),row(60,'short',160000)]});
  assert.equal(third.reason,'recovery_confirmed');
});
