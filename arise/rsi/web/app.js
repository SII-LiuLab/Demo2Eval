'use strict';
const $ = id => document.getElementById(id);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const names = {pick_the_moving_cube:'移动方块抓取',press_rotating_clock:'旋转时钟按压',put_bottles_into_the_bin:'瓶子入桶',put_the_coin_into_the_bin:'硬币入盒',stack_blocks_medium:'积木堆叠'};
const phases = {source:'源准备',warmup:'预热',formal:'正式重建','frozen-batch':'正式重建',comparison:'方法对照',engineering:'难例验证'};
const states = {running:'运行中',paused:'已暂停',prepared:'准备完成',needs_attention:'需要处理',finished:'已收尾'};
const stageNames = ['源准备','M0 预热','方法比较','后续预热','冻结方法','正式重建','最终留出','策略评测','收尾'];
const tag = x => String(x??'').replace(/\b([SMT])(\d+)\b/g,(_,a,b)=>a+[...b].map(d=>'₀₁₂₃₄₅₆₇₈₉'[Number(d)]).join(''));
const metricNames = {ssim:'SSIM',psnr:'PSNR',lpips:'LPIPS'};
const finite = x => typeof x === 'number' && Number.isFinite(x);
const number = (x, metric='ssim') => finite(x) ? x.toFixed(metric==='psnr'?2:4) : '—';
const time = x => x ? new Date(x*1000).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:false}) : '未记录';
const age = x => x == null ? '未知' : x<60 ? Math.floor(x)+' 秒' : x<3600 ? Math.floor(x/60)+' 分钟' : (x/3600).toFixed(1)+' 小时';
const short = x => x ? String(x).slice(0,10) : '未绑定';
const compact = x => x>=1e6 ? (x/1e6).toFixed(2)+' M' : x>=1000 ? (x/1000).toFixed(1)+' k' : String(x||0);
let data, selected, selectedPoint, selectedRun='all', autoScope=true;
// Compare authored markup: browser serialization normalizes boolean attributes.
// Replacing unchanged video nodes on refresh interrupts playback and keyboard focus.
const renderedHTML = new Map();
const setHTML = (id, html) => { if (renderedHTML.get(id) !== html) { $(id).innerHTML=html; renderedHTML.set(id,html); } };
const pointLabel = p => tag(`${p.scene_index!=null?'S'+p.scene_index:'观察'}${p.kind==='native_observation'?' · N'+p.native_index:p.kind==='final_capture'?' · 完整终评':p.assessment_index!=null?' · A'+p.assessment_index:''}`);
const methodLabel = p => tag(p.method)+(p.method_pin?.version?' · '+short(p.method_pin.version):'');
function task() { return data.scenes.find(s=>s.task===selected)||data.scenes[0]; }
function currentRun(t) { return t.runs?.find(r=>r.entity===(selectedRun==='all'?t.active_run:selectedRun))||t.runs?.at(-1); }
function latestMeasured(t) {
  const episode=t.runs?.find(r=>r.entity===t.active_run)?.identity?.episode;
  return t.points?.findLast(p=>p.kind!=='unmeasured_baseline'&&(!episode||p.identity?.episode===episode));
}
function candidates(t,r) {
  const all=t.points||[];
  if(selectedRun!=='all') return all.filter(p=>p.entity===selectedRun);
  const episode=r?.identity?.episode;
  return episode ? all.filter(p=>p.identity?.episode===episode) : r ? r.points : all;
}
function value(p,metric) { return $('view').value==='all' ? p[metric] : p.views?.[$('view').value]?.[metric]; }
function series(p) {
  const i=p.identity||{};
  const known=p.selection_verified&&p.capture_scope?.source_fingerprint&&p.capture_scope?.metric_version;
  return JSON.stringify([i.episode||p.entity,i.phase,p.scope_id||p.capture_scope||{},$('view').value,known?'verified':p.id]);
}
function drawChart(points) {
  const metric=$('metric').value, rows=points.filter(p=>finite(value(p,metric)));
  const el=$('chart'), w=Math.max(290,el.clientWidth), h=w<450?228:260;
  const timeline=points, position=p=>timeline.findIndex(x=>x.id===p.id);
  const margin={l:44,r:18,t:26,b:39}, groups=new Map();
  rows.forEach(p=>{const key=series(p);if(!groups.has(key))groups.set(key,[]);groups.get(key).push(p);});
  if(!rows.length) {
    setHTML('chart','<p class="empty">当前范围还没有这项视觉测量。完整物理重放与视觉评分分别记录；没有数据时不会补零或绘制一条假趋势。</p>');
    setHTML('legend',''); return;
  }
  const minimum=Math.min(...rows.map(p=>value(p,metric))), maximum=Math.max(...rows.map(p=>value(p,metric)));
  const padding=Math.max((maximum-minimum)*.2,metric==='psnr'?.5:.015);
  const low=metric==='psnr'?minimum-padding:Math.max(0,minimum-padding);
  const high=metric==='ssim'?Math.min(1,maximum+padding):maximum+padding;
  const X=i=>margin.l+(timeline.length===1?.5:i/(timeline.length-1))*(w-margin.l-margin.r);
  const Y=v=>h-margin.b-(v-low)/(high-low)*(h-margin.t-margin.b);
  let body='';
  for(let i=0;i<5;i++) {const v=low+(high-low)*i/4,y=Y(v);body+=`<line x1="${margin.l}" x2="${w-margin.r}" y1="${y}" y2="${y}" stroke="var(--line)" stroke-dasharray="2 5"/><text x="${margin.l-9}" y="${y+3}" text-anchor="end">${v.toFixed(metric==='psnr'?1:high-low<.1?3:2)}</text>`;}
  const ticks=timeline.length<6?timeline.map((_,i)=>i):[0,Math.floor((timeline.length-1)/3),Math.floor(2*(timeline.length-1)/3),timeline.length-1];
  ticks.forEach(i=>{body+=`<text x="${X(i)}" y="${h-14}" text-anchor="middle">${esc(pointLabel(timeline[i]))}</text>`;});
  const colors=['#136777','#9a512f','#59689b','#337553'];
  const legends=[];
  let colorIndex=0;
  groups.forEach(group=>{
    const color=colors[colorIndex++%colors.length], verified=group.every(p=>p.selection_verified);
    const line=group.map((p,j)=>(j?'L':'M')+X(position(p)).toFixed(1)+','+Y(value(p,metric)).toFixed(1)).join(' ');
    if(group.length>1)body+=`<path d="${line}" fill="none" stroke="${color}" stroke-width="2" ${verified?'':'stroke-dasharray="5 4"'}/>`;
    group.forEach((p,j)=>{
      const x=X(position(p)), y=Y(value(p,metric)), chosen=p.id===selectedPoint;
      const label=`${pointLabel(p)} · ${methodLabel(p)} · ${p.scope_label||p.stage} · ${metricNames[metric]} ${number(value(p,metric),metric)} · ${time(p.created)}`;
      if(chosen)body+=`<circle cx="${x}" cy="${y}" r="8" fill="${color}" fill-opacity=".13"/>`;
      body+=`<circle tabindex="0" role="button" aria-label="${esc(label)}" cx="${x}" cy="${y}" r="${chosen?4.5:3.5}" fill="${color}" stroke="white" stroke-width="1.5" data-point="${esc(p.id)}" data-tip="${esc(label)}"/>`;
      if(rows.length<=8||chosen)body+=`<text x="${x}" y="${Math.max(13,y-13)}" text-anchor="${position(p)===0?'start':position(p)===timeline.length-1?'end':'middle'}" style="fill:${color}">${esc(tag(p.method))} · ${number(value(p,metric),metric)}</text>`;
    });
    const i=group[0].identity||{}, count=Object.values(group[0].capture_scope?.views||{}).map(x=>x.frames).filter(x=>x!=null);
    legends.push(`<span style="color:${color}"><i ${verified?'':'style="border-top-style:dashed"'}></i>${esc((phases[i.phase]||i.phase||'历程')+' / E'+(i.implementation_epoch??'?')+' / '+(group[0].scope_label||group[0].stage)+(count.length?' · '+[...new Set(count)].join('/')+' 帧':'')+' · '+group.length+' 次测量')}</span>`);
  });
  setHTML('chart',`<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(metricNames[metric])} 按相同源和相同采样协议分组的测量趋势">${body}</svg>`);
  setHTML('legend',legends.join(''));
  $('chart').querySelectorAll('[data-point]').forEach(node=>{
    node.onclick=()=>choosePoint(node.dataset.point);
    node.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();choosePoint(node.dataset.point);}};
    node.onpointermove=e=>{const tip=$('tip');tip.textContent=node.dataset.tip;tip.style.display='block';tip.style.left=Math.max(8,Math.min(e.clientX+12,innerWidth-325))+'px';tip.style.top=Math.min(e.clientY+14,innerHeight-70)+'px';};
    node.onpointerleave=node.onblur=()=>{$('tip').style.display='none';};
  });
}
function choosePoint(id) {selectedPoint=id;$('follow').checked=false;history.replaceState(null,'','#task='+encodeURIComponent(selected)+'&measurement='+encodeURIComponent(id));sceneView();}
function loopView(run, points) {
  const h=run?.health||task().health||{};
  const prior=points.findLast(p=>p.entity!==run?.entity&&p.full_replay===true);
  const awaitingPrior=prior&&!h.full_replay_failures&&!h.full_replay_successes;
  const replayText=awaitingPrior?'历史重放'+(prior.task_success===true?'成功':'失败')+' · 当前实现待测':h.replay_status||'重放未验证';
  $('healthHeadline').textContent={paused:'研究已暂停，不是卡死',blocked:'执行中断，需要恢复',stalled:'研究出现停滞，必须换路',waiting:h.label||'等待后台作业',settled:'本轮已结束，结果见下方',working:'有活动记录，效果仍需验证'}[h.status]||'运行状态尚未核实';
  const activity=h.activity_evidence||{};
  const detail=activity.review_state==='running'?' 专家进程'+(activity.review_worker_alive===true?'存活已核实':activity.review_worker_alive===false?'已退出':'存活尚未核实')+'，本次审查已经过 '+age(activity.review_started_at?Date.now()/1000-activity.review_started_at:null)+'，已有 '+(activity.review_items?.command_execution||0)+' 次工具／计算记录；这不等于质量改善。':'';
  $('healthExplanation').textContent=(h.reason||'还没有足够记录判断是否在推进。')+detail+(awaitingPrior?' 该 demo 的历史完整重放'+(prior.task_success===true?'已成功':'仍失败')+'，保留在下方；当前实现尚未重新测量。':'');
  $('expertLive').hidden=!activity.review_message||activity.review_state!=='running';
  $('expertLive').textContent=activity.review_message?'专家当前观察（尚未完成评审／原生验证）：'+activity.review_message:'';
  $('replayBadge').textContent=replayText;
  $('replayBadge').dataset.state=awaitingPrior?'waiting':h.full_replay_failures?'waiting':h.full_replay_successes?'passed':'unverified';
  const last=h.last_full_replay, status=last?.replay_status;
  const failure=h.first_physical_failure;
  const facts=[
    ['当前负责人',(run?.session?.role||'场景负责人')+' · '+(h.label||'状态待核实')],
    ['上次完整 R',last?(last.task_success===true?'任务成功':last.task_success===false?'任务失败':'任务结果未知')+' · '+(last.physical?.source_duration_s!=null?Number(last.physical.source_duration_s).toFixed(3)+' 秒':'源时钟待核实')+' · 完整性'+(status?.integrity_qualified===true?'合格':status?.integrity_qualified===false?'不合格':'未知'):'尚无完整 R'],
    ['首偏差定位',failure?.first_divergence||'尚未结构化定位；完整失败已保留，下一实验需区分源注册、在手位姿或接触偏差。'],
    ['下一实验',h.next_experiment||run?.appraisal?.intent?.next_step||'负责人尚未提交具体下一实验'],
    ['最近实证改善',h.last_gain_at?time(h.last_gain_at):'尚无可比测量证明改善'],
  ];
  setHTML('taskBrief',facts.map(([label,text])=>`<dt>${esc(label)}</dt><dd>${esc(text)}</dd>`).join(''));
  $('flowStatus').textContent=h.label||'等待记录';$('flowStatus').dataset.state=h.status||'unverified';
  $('flowReason').textContent=h.full_replay_failures?'已保留失败证据；需要通过源轨迹、布局与接触诊断解决，切换外观工作不能计为重放成功。':'当前循环依据实际记录显示。';
  setHTML('loopBranches',(h.nodes||[]).filter(n=>['expert','method'].includes(n.id)).map(n=>`<div data-state="${esc(n.state)}"><b>${esc(n.id==='expert'?'专家探索与纠偏':'方法比较、继承与复用')}</b><small>${n.id==='expert'?'评审 '+(n.requested||0)+' 次发起 · '+(n.completed||0)+' 次完成':'发布 '+(n.published||0)+' 个版本 · '+(n.applications||0)+' 次应用'}${n.state==='active'?' · 正在处理':''}</small><span>${n.id==='expert'?'解释卡点 · 实做探测 · 指导换路':'比较版本 · 保留经验 · 下次实际使用'}</span></div>`).join(''));
  setHTML('loop',(h.nodes||[]).filter(n=>!['expert','method'].includes(n.id)).map(n=>`<li data-state="${esc(n.state)}"><b>${esc(n.label)}</b><small>${n.events?'有 '+n.events+' 条活动记录':'未单独记录'}${n.state==='active'?' · 当前':''}</small></li>`).join(''));
  setHTML('flowFacts',`<span class="${h.full_replay_failures||awaitingPrior?'warn':''}">${esc(replayText)}${h.full_replay_failures?' · 连续 '+h.full_replay_failures+' 次完整失败':''}</span><span>${awaitingPrior?'历史最近实测':'最近实测反馈'} <strong>${time(h.last_measurement_at||prior?.created)}</strong></span><span>扣除等待的未评估时间 <strong>${age(h.effective_unassessed_s)}</strong></span><span>最后已证实改善 <strong>${time(h.last_gain_at)}</strong></span>`);
}
function sceneView() {
  const t=task();if(!t)return;
  const r=currentRun(t), points=candidates(t,r);
  $('sceneTitle').textContent=names[t.task]||t.task;
  $('sceneMeta').textContent=`${phases[r?.identity?.phase]||r?.identity?.phase||t.state?.phase||'尚未入场'}${r?.identity?.round?' · 第 '+r.identity.round+' 轮预热':''} · demo ${r?.identity?.episode||'未绑定'}`;
  $('methodMark').textContent=tag(r?.method||t.method)+(r?.method_pin?.version?' · '+short(r.method_pin.version):'')+Object.entries(r?.capability_pins||{}).map(([k,v])=>' / '+k+'@'+short(v.version)).join('');
  const options='<option value="all">同一 demo 的全部历程</option>'+(t.runs||[]).map(x=>`<option value="${esc(x.entity)}">${esc((phases[x.identity?.phase]||'历程')+(x.identity?.round?' W'+x.identity.round:'')+' / '+x.method+' / E'+(x.identity?.implementation_epoch??'?')+' / '+x.entity.slice(-18))}</option>`).join('');
  setHTML('runSelect',options);$('runSelect').value=selectedRun;
  const scopes=[...new Set(points.filter(p=>['ssim','psnr','lpips'].some(k=>finite(p[k]))).map(p=>p.scope_label||'范围未记录'))];
  const oldScope=$('scope').value;
  setHTML('scope','<option value="all">全部范围（分别连线）</option>'+scopes.map(s=>`<option value="${esc(s)}">${esc(s)}</option>`).join(''));
  $('scope').value=scopes.includes(oldScope)?oldScope:'all';
  if(autoScope){$('scope').value='all';autoScope=false;}
  const views=[...new Set(points.flatMap(p=>Object.keys(p.views||{})))],oldView=$('view').value;
  setHTML('view','<option value="all">保守汇总</option>'+views.map(v=>`<option value="${esc(v)}">${esc({top:'顶视',left:'左腕',right:'右腕'}[v]||v)} · 均值</option>`).join(''));
  $('view').value=views.includes(oldView)?oldView:'all';
  const filtered=points.filter(p=>$('scope').value==='all'||p.scope_label===$('scope').value);
  const scored=filtered.filter(p=>finite(value(p,$('metric').value)));
  const measured=filtered.filter(p=>p.kind!=='unmeasured_baseline');
  if($('follow').checked||!filtered.some(p=>p.id===selectedPoint))selectedPoint=(scored.at(-1)||measured.at(-1)||filtered.at(-1))?.id;
  const p=filtered.find(x=>x.id===selectedPoint);
  if(p)$('methodMark').textContent='当前查看 '+pointLabel(p)+' / '+methodLabel(p);
  setHTML('candidate',points.map(x=>`<option value="${esc(x.id)}">${esc(pointLabel(x)+' / '+tag(x.method)+' / '+(x.scope_label||x.stage)+' / '+time(x.created))}</option>`).join(''));
  $('candidate').value=selectedPoint||'';
  $('candidate').disabled=!points.length;
  const latest=points.findLast(p=>p.kind!=='unmeasured_baseline')||points.at(-1);
  $('latestCandidate').textContent=latest?(latest.kind==='unmeasured_baseline'?'最新未测基线 ':'最新实测 ')+pointLabel(latest)+' / '+tag(latest.method):'';
  loopView(r,points);
  setHTML('metricReadout',Object.entries(metricNames).map(([key,label])=>`<div><dt>${label}</dt><dd>${number(p?value(p,key):null,key)}${key==='psnr'&&finite(p?value(p,key):null)?' <small>dB</small>':''}</dd></div>`).join(''));
  drawChart(filtered);
  $('chartScope').textContent='相同源指纹、执行条件、采样帧、视角与指标协议才连线，可跨方法比较。未知协议只显示独立点。当前 '+scored.length+' 个真实测量点。';
  const evidenceRun=p?(t.runs||[]).find(x=>x.entity===p.entity)||r:r;
  $('selectedMark').textContent=p?pointLabel(p)+' · '+time(p.created)+' · '+methodLabel(p):'尚无测量';
  setHTML('measurementVerdict',p?`<span>${p.kind==='native_observation'?'原生工具试验（未正式评估）':p.kind==='unmeasured_baseline'?'初始可运行基线（尚未原生测量）':p.kind==='final_capture'?'完整终评':p.kind==='assessment'?'正式候选评估':'工具诊断测量'}</span><span>完整重放 <strong>${p.full_replay===true?'已完成':p.full_replay===false?'未完整':'未记录'}</strong></span><span>任务结果 <strong>${p.task_success===true?'成功':p.task_success===false?'失败':'未知'}</strong></span><span>候选 <strong>${esc(short(p.candidate||p.scene_sha256))}</strong></span><span>${esc(p.scope_label||p.stage)}</span>`:'<span>工具和会话存活不能代替测量。</span>');
  const intent=p?.intent;
  $('ownerText').textContent=p?.kind==='unmeasured_baseline'?'当前仅完成初始结构和资源检查，不能据此判断重放效果。过程中的观察见上方；下一次原生测量会单独记录。':intent?.defect||'这条测量尚未绑定场景负责人的综合判断。需要同时查看图像、接触和源轨迹，不能只凭单个分数下结论。';
  setHTML('intent',intent?['change','expected_effect','next_step'].filter(k=>intent[k]).map(k=>`<dt>${{change:'本次修改',expected_effect:'预期',next_step:'下一步'}[k]}</dt><dd>${esc(intent[k])}</dd>`).join(''):'');
  const diagnosis=p?.diagnosis?.observation||p?.diagnosis||'';
  $('diagnosis').textContent=({'Objects lifted but the task failed. Inspect transport, placement and release.':'已发生抬升，但完整任务未通过：继续检查持握后的运输、交接与放置。','Native task succeeded; inspect visual/deployment agreement separately.':'任务判据已通过；视觉、控制响应和策略一致性仍需分别验证。'})[diagnosis]||diagnosis;
  const images=p?p.images||[]:evidenceRun?.images||[];
  $('imageScope').textContent=p?(images.length?'绑定所选测量 · '+short(p.scene_sha256||p.candidate):'该次测量未保存配图，不借用其他候选画面'):'当前会话的已保存观察';
  setHTML('images',images.length?images.map((url,i)=>`<a href="${esc(url)}" target="_blank" rel="noopener"><img src="${esc(url)}" alt="${esc((names[t.task]||t.task)+' '+(p?pointLabel(p):'当前观察')+' 证据图 '+(i+1))}" loading="lazy">查看原图 ${i+1}</a>`).join(''):'<p class="note">暂无与当前选择准确绑定的图像。</p>');
  const videos=p?p.videos||[]:evidenceRun?.videos||[];
  setHTML('videos',videos.filter(v=>v.url).map(v=>`<div><p class="note">${esc(v.view)} · 已保存回放</p><video controls preload="none" src="${esc(v.url)}"></video></div>`).join(''));
  $('session').textContent=JSON.stringify({measurement:p,session:evidenceRun?.session,source_identity:evidenceRun?.identity,owner_action:evidenceRun?.appraisal},null,2);
  const ownedReviews=(data.reviews||[]).filter(x=>x.entity===(evidenceRun?.entity||t.active_run)&&(!p?.run||x.measurement_run===p.run||x.observations?.some(o=>(o.feedback?.run||o.feedback?.fit_feedback?.run)===p.run)));
  const lastCompleted=ownedReviews.findLast(x=>x.state==='completed');
  const reviews=[...new Set([lastCompleted,...ownedReviews.slice(-2)].filter(Boolean))].sort((a,b)=>a.created-b.created);
  setHTML('reviews',reviews.length?reviews.map(x=>{
    const q=x.review||{},i=q.intervention;
    if(x.state!=='completed')return `<blockquote><div class="review-head">评审未完成 · ${time(x.created)}</div><p>${esc(x.error||'没有取得有效评审结论')}</p><p class="next">这是评审流程问题，未计为场景改善。已保留候选，继续采用可执行的恢复或替代路线。</p></blockquote>`;
    return `<blockquote><div class="review-head"><b>独立专家 · 已完成</b><time>${time(x.created)}</time><span>${esc({improved:'改善',regressed:'退化',mixed:'有改善也有缺项','insufficient-evidence':'证据仍不足'}[q.verdict]||q.verdict||'')}</span></div><p>${esc(q.assessment||q.defects?.join(' ')||'')}</p>${i?`<p class="next"><b>下一步 · ${esc({scene:'场景修复',method:'方法改进',host:'宿主修复',appearance:'外观细化',source:'源证据'}[i.route]||i.route)}</b><br>${esc(i.objective)}</p>`:''}${q.repair_plan?.length?'<ol>'+q.repair_plan.map(a=>'<li>'+esc(a)+'</li>').join('')+'</ol>':''}<p class="next">${esc(i?.next_test||q.verification||q.next_test||'')}</p><details><summary>依据、替代解释与不确定性</summary><pre>${esc(JSON.stringify(q,null,2))}</pre></details></blockquote>`;
  }).join(''):'<p class="note">这个会话尚无评审结果。触发请求不等于专家已给出结论。</p>');
  $('historyCount').textContent=' · '+points.length;
  setHTML('history',points.slice().reverse().map(p=>`<tr><td><button class="record" data-id="${esc(p.id)}">${esc(pointLabel(p))}</button></td><td>${time(p.created)}</td><td>${esc(methodLabel(p))}</td><td>${number(p.ssim)}</td><td>${number(p.psnr,'psnr')}</td><td>${p.full_replay===true?'完整':p.full_replay===false?'未完整':'—'}</td><td>${p.task_success===true?'成功':p.task_success===false?'失败':'未知'}</td></tr>`).join(''));
  $('history').querySelectorAll('[data-id]').forEach(b=>{b.onclick=()=>{$('scope').value='all';choosePoint(b.dataset.id);};});
}
function phaseIndex() {
  const p=data.state.phase||'';
  if(p.includes('收尾'))return 8;if(p.includes('策略'))return 7;
  if(data.jobs.some(j=>j.context?.phase==='test'))return 6;
  if(p.includes('正式'))return 5;if(p.includes('冻结'))return 4;
  if(data.method_sessions.some(s=>s.state==='running')||data.jobs.some(j=>j.capability==='method-pipeline-validator'))return 2;
  if(p.includes('预热')||p.includes('比较'))return data.methods.some(m=>m.kind!=='baseline'&&m.role!=='capability')?3:1;
  return 0;
}
function jobView(j) {
  const p=j.progress;
  let progress='';
  if(p&&finite(p.step)&&finite(p.total)&&p.total>0)progress=`<progress max="${p.total}" value="${p.step}" aria-label="作业迭代进度"></progress><small>迭代 ${p.step} / ${p.total}；这不是质量分数。</small>`;
  return `<div class="job"><b>${esc(j.capability)}</b> · ${j.state==='queued'?'等待资源':'执行中'}<small>${esc(j.id)} · ${time(j.started)} 启动${j.timeout_s?' · 执行上限 '+age(j.timeout_s):''}</small>${progress}</div>`;
}
function render() {
  const s=data.state||{};
  $('phase').textContent=data.engineering_only&&s.phase==='单场景闭环试运行'?'源重建工程验证':s.phase||'重建与方法持续进化';$('identity').textContent=data.experiment;
  const paused=data.host?.pause_present||s.state==='paused';
  $('status').textContent=paused?'已暂停':states[s.state]||s.state||'状态未知';$('status').dataset.state=paused?'paused':s.state;
  $('updated').textContent='报告更新 '+time(data.report_updated);
  $('connection').textContent=data.report_error?'快照读取失败 · 保留已知记录':'只读报告 · 在线';$('signal').className='signal '+(data.report_error?'offline':'online');
  const attention=data.report_error?.reason||data.attention?.error||data.attention?.reason;
  $('attention').hidden=!attention||data.attention_is_historical_pause&&!data.report_error;
  $('pauseHistory').hidden=!data.attention_is_historical_pause;
  $('pauseHistoryText').textContent=data.attention_is_historical_pause?'暂停时留下的历史记录，未当作当前故障：'+attention:'';$('attention').textContent=attention?(data.attention_is_historical_pause?'暂停时的历史中断记录：':'')+attention:'';
  setHTML('stages',data.engineering_only?'<span class="current">源理解 · 修正 · 全长 R</span><span>专家与方法按证据介入，正式批次未启动</span>':s.phase?.includes('工程')?'<span class="current">工程验证</span><span>不计作五任务留出测试</span>':stageNames.map((name,i)=>`<span class="${i===phaseIndex()?'current':''}" ${i===phaseIndex()?'aria-current="step"':''}>${name}</span>`).join(''));
  if(!selected&&location.hash){const link=new URLSearchParams(location.hash.slice(1));selected=link.get('task');selectedPoint=link.get('measurement');if(selectedPoint){$('follow').checked=false;autoScope=false;}}
  if(!data.scenes.some(t=>t.task===selected)){selected=data.scenes.find(t=>['working','waiting'].includes(t.health?.status))?.task||data.scenes[0]?.task;selectedPoint=null;}
  $('sceneCount').textContent=data.scenes.length+' 个';$('sceneListTitle').textContent=data.scenes.length===5?'五个场景':'验证任务';
  setHTML('scenes',data.scenes.map(t=>{const p=latestMeasured(t);return `<button data-task="${esc(t.task)}" class="${selected===t.task?'selected':''}" aria-pressed="${selected===t.task}"><b>${esc(names[t.task]||t.task)}</b><span class="case-mark">${esc(tag(p?.method||t.method||'未绑定'))} · ${p?'最近实测 S'+(p.scene_index??'?'):'未测基线 S'+(t.scene_index??0)}</span><small>${esc(t.health?.label||t.state?.state||'尚未入场')} · ${(t.points||[]).filter(p=>finite(p.ssim)||finite(p.psnr)||finite(p.lpips)).length} 次视觉测量</small></button>`;}).join(''));
  $('scenes').querySelectorAll('[data-task]').forEach(b=>{b.onclick=()=>{selected=b.dataset.task;selectedRun='all';selectedPoint=null;autoScope=true;$('follow').checked=true;history.replaceState(null,'','#task='+encodeURIComponent(selected));render();};});
  const u=data.usage||{};
  setHTML('usage',[['CLI 调用 / 会话',(u.cli_calls||0)+' / '+(u.sessions||0)],['输入 token 已知值',compact(u.input_tokens)],['输出 token 已知值',compact(u.output_tokens)],['未结算调用',u.unsettled_calls||0],['总经过（含暂停）',finite(s.started)?age(Date.now()/1000-s.started):'未记录']].map(([a,b])=>`<dt>${a}</dt><dd>${esc(b)}</dd>`).join(''));
  $('jobCount').textContent=data.jobs.length+' 个作业';
  setHTML('jobs',data.jobs.length?data.jobs.map(jobView).join(''):'<p class="note">当前没有工具作业。这不代表重放或任务已经成功。</p>');
  setHTML('methods',data.methods.length?data.methods.map(m=>`<div class="method"><b class="version">${esc(tag(m.label))}</b> · ${esc(m.kind==='baseline'?'基线归档':m.role==='capability'?'可复用工具发布':'方法比较后发布')}<small>${esc(m.name)} @ ${esc(short(m.candidate))} · ${time(m.created)}</small><small>程序执行 ${m.program_executions??'未知'} · 指导进入实测 ${m.guidance_observations??'未知'} · 下游观测 ${m.downstream_observations??'未知'} · 因果收益 ${m.measured_benefits?m.measured_benefits+' 次':'尚未证明'}</small></div>`).join(''):'<p class="note">尚无方法发布记录。能力探测和准备工作单独记账。</p>');
  const h=data.research_health||{};
  setHTML('reportTabs',(data.related_reports||[]).map(r=>`<a href="${esc(r.url)}" ${r.url===location.origin+'/'?'aria-current="page"':''}>${esc(r.label)}</a>`).join(''));
  $('health').textContent=`专家：请求 ${h.review_requested||0} / 完成 ${h.review_completed||0} / 历史超时 ${h.review_timed_out||0}。本轮源重建：${h.full_replays||0} 次完整 R，${h.task_successes||0} 次任务成功。另有保留回归 ${h.retained_regressions?.runs||0} 次、成功 ${h.retained_regressions?.task_successes||0} 次；专家与其他诊断 ${h.other_native_diagnostics||0} 次。`;
  $('controlPath').textContent=data.control?data.control+' {status | pause | resume}':'工程只读报告；研究控制仍由原宿主管理。';
  sceneView();
}
async function refresh() {
  const controller=new AbortController(), timer=setTimeout(()=>controller.abort(),8000);
  try {
    const r=await fetch('/api/status',{cache:'no-store',signal:controller.signal});
    if(!r.ok)throw Error(r.status);
    data=await r.json();render();
  } catch(e) {$('connection').textContent='报告连接中断 · 保留上次快照';$('signal').className='signal offline';}
  finally {clearTimeout(timer);setTimeout(refresh,5000);}
}
$('candidate').onchange=()=>{$('scope').value='all';choosePoint($('candidate').value);};
$('runSelect').onchange=()=>{selectedRun=$('runSelect').value;selectedPoint=null;$('follow').checked=true;sceneView();};
$('scope').onchange=()=>{$('follow').checked=false;data&&sceneView();};
for(const id of ['view','metric','follow'])$(id).onchange=()=>data&&sceneView();
let resizeTimer;
window.addEventListener('resize',()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(()=>data&&sceneView(),120);});
refresh();
