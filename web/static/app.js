import {icon,hydrate} from './icons.js';
const byId=id=>document.getElementById(id);
const esc=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const n=value=>new Intl.NumberFormat('ru-RU').format(value);
const pct=(value,digits=0)=>new Intl.NumberFormat('ru-RU',{style:'percent',maximumFractionDigits:digits}).format(value);
const dateTime=s=>new Intl.DateTimeFormat('ru-RU',{dateStyle:'short',timeStyle:'short'}).format(new Date(s));
const views={queue:['Проверка рубрик','Сверьте предложение с описанием диафильма и сохраните решение.'],saved:['Отложенные','Карточки, к которым вы решили вернуться.'],history:['Журнал решений','Кто и когда подтвердил, исправил или отклонил рубрику.'],rubrics:['Справочник рубрик','Выберите тематический раздел, чтобы открыть его записи.']};
const workloads=[
 {key:'all',field:'total',icon:'film',label:'Весь каталог'},
 {key:'pending',field:'pending',icon:'layers',label:'В очереди'},
 {key:'priority',field:'priority',icon:'flag',label:'Требуют внимания'},
 {key:'reviewed',field:'reviewed',icon:'checkcircle',label:'Проверено'}
];
const statuses={pending:'В очереди',accepted:'Подтверждено',corrected:'Исправлено',rejected:'Отклонено'};
const state={view:'queue',page:1,scope:'pending',priority:false,rubric:'',search:'',filters:false,list:null,record:null,
 stats:null,user:null,csrf:'',rubrics:[],mobile:false,queueSeq:0,detailSeq:0,navSeq:0,busy:false,historyPage:1};
const drafts=new Map();
let searchTimer,toastTimer,dialogSubmit;
function title(code){return state.rubrics.find(r=>r.code===code)?.title||code;}
function toast(message,error=false){
 const t=byId('toast');clearTimeout(toastTimer);t.textContent=message;t.classList.toggle('error',error);t.hidden=false;
 toastTimer=setTimeout(()=>{t.hidden=true;},error?7000:3500);
}
function errorText(err){return err?.message||'Не удалось выполнить действие.';}
function connection(ok){
 const el=byId('connection');if(!el)return;
 el.innerHTML='<b></b>'+(!ok?'Нет связи':state.team?'Общая база':'Локальная база');el.classList.toggle('off',!ok);
}
async function api(path,opts={}){
 let response;
 try{response=await fetch('/api/'+path,{credentials:'same-origin',cache:'no-store',...opts,
  headers:{'Content-Type':'application/json','X-CSRF-Token':state.csrf,...opts.headers}});}
 catch{connection(false);throw Error('Нет связи с сервером. Проверьте подключение и повторите действие.');}
 connection(true);
 const body=await response.json();
 if(!response.ok){
  if(response.status===401 && path!=='login' && state.user){state.user=null;location.reload();}
  const e=Error(body.error||'Запрос не выполнен.');e.status=response.status;e.data=body;throw e;
 }
 return body;
}
function button(action,label,ico,kind='secondary'){return `<button type="button" class="btn ${kind}" data-action="${action}">${ico?icon(ico):''}${label}</button>`;}
function empty(ico,heading,info,extra=''){return `<div class="empty"><span class="empty-icon">${icon(ico)}</span><h3>${esc(heading)}</h3><p>${esc(info)}</p>${extra}</div>`;}
function badge(status){return `<span class="pill ${status==='rejected'?'red':status==='pending'?'':'green'}">${icon(status==='rejected'?'x':status==='pending'?'clock':'check')}${statuses[status]}</span>`;}
function modal(heading,body,footer,onSubmit){
 const d=byId('dialog');if(d.open)d.close();
 byId('dialog-content').innerHTML=`<form id="dialog-form"><div class="dialog-head"><h2 id="dialog-title">${esc(heading)}</h2><button type="button" class="icon-btn" data-action="close" aria-label="Закрыть">${icon('x')}</button></div><div class="dialog-body">${body}<p class="form-error" id="dialog-error" role="alert"></p></div><div class="dialog-footer">${button('close','Отмена','', 'secondary')}<button class="btn primary" type="submit">${esc(footer)}</button></div></form>`;
 d.setAttribute('aria-labelledby','dialog-title');dialogSubmit=onSubmit;d.showModal();
}
function dismiss(){if(byId('dialog').open)byId('dialog').close();}
function pageControls(page,size,total,prefix){
 const pages=Math.max(1,Math.ceil(total/size));
 return `<div class="pager"><span>Страница ${n(page)} из ${n(pages)}</span><div>
 <button class="icon-btn" data-action="${prefix}-prev" aria-label="Предыдущая страница" ${page<=1?'disabled':''}>${icon('left')}</button>
 <button class="icon-btn" data-action="${prefix}-next" aria-label="Следующая страница" ${page>=pages?'disabled':''}>${icon('chevron')}</button></div></div>`;
}
async function updateStats(){
 const s=await api('stats');state.stats=s;
 byId('stats').innerHTML=workloads.map(({key,field,icon:ico,label})=>`<button class="workload" data-workload="${key}" aria-label="${label}: ${n(s[field])}"><span class="workload-label">${icon(ico)}${label}</span><strong>${n(s[field])}</strong></button>`).join('');
 syncWorkload();
 const progress=s.total?s.reviewed/s.total:0;
 byId('progress-pct').textContent=pct(progress,1);byId('progress-bar').style.width=progress*100+'%';
 byId('progress-text').textContent=`${n(s.reviewed)} из ${n(s.total)} записей`;
 byId('saved-total').hidden=!s.saved;byId('saved-total').textContent=n(s.saved);
}
function syncWorkload(){
 const key=state.view==='queue' && !state.search && !state.rubric
    ? (state.priority ? (state.scope==='pending'?'priority':'') : state.scope) : '';
 document.querySelectorAll('[data-workload]').forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.workload===key)));
}
function closeMenu(){byId('side').classList.remove('open');byId('scrim').hidden=true;}
function navName(){
 const [label,sub]=views[state.view];byId('title').textContent=label;byId('subtitle').textContent=sub;
 byId('breadcrumb').textContent=label;document.title=label+' · Кадротека';
 document.querySelectorAll('[data-view]').forEach(el=>{
  el.setAttribute('aria-label',views[el.dataset.view][0]);
  el.title=views[el.dataset.view][0];
  el.classList.toggle('active',el.dataset.view===state.view);
  if(el.dataset.view===state.view)el.setAttribute('aria-current','page');else el.removeAttribute('aria-current');
 });
}
async function navigate(view,{rubric='',recordId=null,workload=null}={}){
 if(!views[view])return;
 clearTimeout(searchTimer);closeMenu();state.navSeq++;state.queueSeq++;state.detailSeq++;
 Object.assign(state,{view,page:1,search:'',priority:false,rubric,scope:view==='saved'?'saved':rubric||recordId?'all':'pending',filters:!!rubric,mobile:!!recordId,list:null,record:null,historyPage:1});
 if(workload){
  state.priority=workload==='priority';
  state.scope=state.priority?'pending':workload;
 }
 byId('stats').hidden=view!=='queue';
 navName();syncWorkload();
 if(view==='rubrics'){drawRubrics();return;}
 if(view==='history'){await loadHistory();return;}
 drawDesk();
 await loadQueue(recordId,!!recordId);
 if(recordId && state.view===view && !state.list?.items.some(row=>row.id===recordId))await selectRecord(recordId,true);
}
function drawDesk(){
 byId('view').innerHTML=`<div class="desk ${state.mobile?'mobile-detail':''}" id="desk">
 <section class="panel queue" aria-label="Очередь записей"><div class="queue-head"><div class="heading-row"><h2>${state.view==='saved'?'Отложенные записи':'Очередь записей'}</h2>
 <button class="icon-btn" data-action="filters" aria-label="Фильтры" title="Фильтры" aria-expanded="false">${icon('filter')}</button></div>
 <label class="search">${icon('search')}<input type="search" id="search" maxlength="180" placeholder="Название, автор, год или ID" aria-label="Поиск по названию, автору, году или ID" autocomplete="off"><kbd aria-hidden="true">/</kbd></label>
 <div class="segments" id="segments"></div><div id="filter-box" class="filter-box" hidden></div></div>
 <div id="list"><div class="loading">Загрузка записей…</div></div></section>
 <section class="panel detail" id="detail" aria-label="Карточка диафильма"><div class="loading">Загрузка карточки…</div></section></div>`;
 drawFilters();
}
function drawFilters(){
 const saved=state.view==='saved';
 byId('segments').innerHTML=`<button class="segment ${!state.priority?'sel':''}" data-action="nopriority" aria-pressed="${!state.priority}">Любой приоритет</button><button class="segment ${state.priority?'sel':''}" data-action="priority" aria-pressed="${state.priority}">С отметкой</button>`;
 const box=byId('filter-box');box.hidden=!state.filters;
 const btn=document.querySelector('[data-action="filters"]');btn.classList.toggle('on',!!state.rubric||state.filters||state.scope!==(saved?'saved':'pending'));btn.setAttribute('aria-expanded',String(state.filters));
 box.innerHTML=`<label for="filter-rubric">Первая предложенная рубрика</label><select id="filter-rubric"><option value="">Все рубрики</option>${state.rubrics.map(r=>`<option value="${r.code}" ${r.code===state.rubric?'selected':''}>${esc(r.title)}</option>`).join('')}</select>`+
 (saved?'':`<label for="filter-state">Статус решения</label><select id="filter-state">${[['pending','В очереди'],['all','Все статусы'],['reviewed','Все проверенные'],...Object.entries(statuses).filter(([s])=>s!=='pending')].map(([v,l])=>`<option value="${v}" ${state.scope===v?'selected':''}>${l}</option>`).join('')}</select>`);
}
async function loadQueue(wanted=null,locate=false,position=0){
 syncWorkload();
 const seq=++state.queueSeq;state.detailSeq++;
 const params=new URLSearchParams({page:state.page,scope:state.scope,q:state.search,rubric:state.rubric,priority:state.priority?'1':'0'});
 if(locate && wanted)params.set('focus',wanted);
 let result;
 try{result=await api('records?'+params);}
 catch(err){if(seq===state.queueSeq && byId('list')){byId('list').innerHTML=empty('info','Очередь недоступна',errorText(err),button('retry','Повторить','undo'));byId('detail').innerHTML='';state.record=null;}return;}
 if(seq!==state.queueSeq || !byId('list'))return;
 state.list=result;state.page=result.page;
 const items=result.items;
 const scopeLabel=state.view==='saved'?'Отложенные':state.scope==='all'?'Весь каталог':state.scope==='reviewed'?'Проверенные':statuses[state.scope];
 const filters=[scopeLabel,state.priority?'Требуют внимания':'',state.rubric?title(state.rubric):''].filter(Boolean);
 byId('list').innerHTML=`<div class="queue-count"><span>${esc(filters.join(' · '))} <b>${n(result.total)}</b></span><span>Вероятность</span></div>`+
 (items.length?`<div class="records">${items.map(r=>`<button class="record" data-id="${r.id}" title="${esc(r.title)}">
 <span class="record-ico ${r.flagged?'flagged':''}">${icon(r.saved?'bookmark':'film')}</span>
 <span class="record-text"><strong>${esc(r.title)}</strong><small>${esc([r.author||'Автор не указан',r.year].filter(Boolean).join(' · '))}</small></span>
 <span class="score ${r.flagged?'warn':''}">${r.state!=='pending'?icon('check'):''}${pct(r.p1)}</span></button>`).join('')}</div>`:
 empty('search','Записей нет',state.scope==='saved'?'Здесь появятся карточки, отмеченные закладкой.':'Попробуйте другой запрос или измените фильтры.',state.search||state.priority||state.filters?button('clear-filters','Сбросить фильтры','undo'):''))
 +pageControls(result.page,result.size,result.total,'queue');
 const id=items.find(r=>r.id===wanted)?.id||items[Math.min(Math.max(0,position),items.length-1)]?.id;
 if(id){await selectRecord(id,false);}
 else{state.record=null;state.mobile=false;byId('desk').classList.remove('mobile-detail');byId('detail').innerHTML=empty('film','Карточка диафильма','Выберите запись в очереди.');}
}
async function selectRecord(id,mobile){
 const seq=++state.detailSeq;
 const panel=byId('detail');if(!panel)return;
 if(mobile){state.mobile=true;byId('desk').classList.add('mobile-detail');}
 panel.setAttribute('aria-busy','true');
 document.querySelectorAll('[data-id]').forEach(row=>{const active=Number(row.dataset.id)===id;row.classList.toggle('active',active);row.setAttribute('aria-pressed',String(active));});
 state.record=null;
 try{
  const rec=await api('records/'+id);if(seq!==state.detailSeq)return;
  state.record=rec;drawRecord();
  if(mobile && window.matchMedia('(max-width:640px)').matches)panel.querySelector('.mobile-back')?.focus();
 }catch(err){if(seq===state.detailSeq)panel.innerHTML=empty('info','Карточка недоступна',errorText(err),button('retry','Повторить','undo'));}
 finally{if(seq===state.detailSeq)panel.removeAttribute('aria-busy');}
}
function drawRecord(){
 const r=state.record,p=byId('detail');if(!r||!p)return;
 const done=r.state!=='pending',draft=drafts.get(r.id)??r.note;
 const chosen=r.labels.map(title).join('; ');
 const list=state.list,index=list?.items.findIndex(x=>x.id===r.id)??-1;
 const absolute=index<0?-1:(list.page-1)*list.size+index;
 p.innerHTML=`<div class="detail-inner"><button class="plain mobile-back" data-action="back">${icon('left')}К очереди</button>
 <div class="detail-top"><span class="record-ref">${icon('film')}${esc(r.catalog_id)}</span><div class="card-tools">
 ${absolute>=0?`<span class="position">${n(absolute+1)} из ${n(list.total)}</span>`:''}
 <button class="icon-btn" data-action="previous-record" aria-label="Предыдущая запись" title="Предыдущая запись" ${absolute<=0?'disabled':''}>${icon('left')}</button>
 <button class="icon-btn" data-action="next-record" aria-label="Следующая запись" title="Следующая запись" ${absolute<0||absolute>=list.total-1?'disabled':''}>${icon('chevron')}</button>
 <button class="icon-btn ${r.saved?'saved':''}" data-action="bookmark" aria-label="${r.saved?'Убрать из отложенных':'Отложить запись'}" title="${r.saved?'Убрать из отложенных':'Отложить запись'}" aria-pressed="${!!r.saved}">${icon('bookmark')}</button></div></div>
 <h2>${esc(r.title)}</h2><div class="metadata"><span class="meta">${icon('user')}${esc(r.author||'Автор не указан')}</span><span class="meta">${icon('calendar')}${esc(r.year||'Год не указан')}</span>
 ${r.flagged?`<span class="pill amber">${icon('flag')}Требует внимания</span>`:''}</div>
 <div class="suggestion"><div class="model-label">${icon('tag')}Предложенная рубрика</div><div class="proposal-row"><strong>${esc(title(r.first))}</strong><b title="Вероятность ансамбля">${pct(r.p1,1)}</b></div>
 <div class="meter" aria-hidden="true"><span style="width:${r.p1*100}%"></span></div></div>
 <div class="alt"><span><small>Альтернативная рубрика</small>${esc(title(r.second))}</span><b>${pct(r.p2,1)}</b></div>
 </div>
 <div class="decision"><div class="spread"><span class="decision-title">Решение библиографа</span>${done?badge(r.state):`<button class="note-control" data-action="note">${icon('note')}Комментарий</button>`}</div>
 ${done?`<div class="saved-info">${esc(chosen||'Предложение отклонено')}<br><small>${esc(r.reviewer_name||'')} · ${esc(dateTime(r.reviewed_at))}</small>${r.note?`<p class="note">${esc(r.note)}</p>`:''}</div>`:
 `<textarea id="record-note" maxlength="2000" aria-label="Комментарий библиографа" placeholder="Комментарий к решению" class="field note-input" ${draft?'':'hidden'}>${esc(draft)}</textarea>`}
 <div class="decision-buttons">${done?button('reopen','Вернуть в очередь','undo')+button('edit','Исправить','edit','ghost'):
 button('accept','Подтвердить','check','primary')+button('edit','Исправить','edit')+button('reject','Отклонить','x','ghost')}</div></div>
 <details class="evidence forecast"><summary>${icon('info')}Основания прогноза ${icon('down')}</summary>
 <dl>${r.features?`<dt>Ключевые признаки</dt><dd>${esc(r.features)}</dd>`:''}<dt>Разброс MC Dropout</dt><dd>${r.spread.toLocaleString('ru-RU',{maximumFractionDigits:3})}</dd><dt>Рубрики выше порога</dt><dd>${esc(r.above.map(title).join('; ')||'Нет')}</dd><dt>Рубрики по копии</dt><dd>${esc(r.copies.map(title).join('; ')||'Нет размеченной копии')}</dd></dl></details>`;
}
async function bookmark(){
 const r=state.record;if(!r||state.busy)return;state.busy=true;
 try{
  const result=await api(`records/${r.id}/bookmark`,{method:'PUT',body:JSON.stringify({saved:!r.saved})});
  if(state.record?.id===r.id){r.saved=result.saved;drawRecord();}
  await updateStats();
  if(byId('list'))await loadQueue(r.id);
  toast(result.saved?'Запись отложена':'Закладка снята');
 }finally{state.busy=false;}
}
async function decide(r,action,labels,note){
 if(state.busy)return;state.busy=true;
 const seq=state.navSeq,items=state.list?.items||[],index=items.findIndex(x=>x.id===r.id),next=items[index+1]?.id;
 document.querySelectorAll('.decision-buttons button,#dialog-form button[type="submit"]').forEach(b=>b.disabled=true);
 try{
  await api(`records/${r.id}/review`,{method:'POST',body:JSON.stringify({revision:r.revision,state:action,labels,note})});
  drafts.delete(r.id);dismiss();toast(action==='pending'?'Запись возвращена в очередь':'Решение сохранено');
  await updateStats();if(seq===state.navSeq && byId('list'))await loadQueue(action==='pending'?r.id:next,false,index);
 }catch(err){
  if(err.status===409){dismiss();if(state.record?.id===r.id){state.record=err.data.record;drawRecord();}toast(err.message,true);}
  else throw err;
 }finally{state.busy=false;document.querySelectorAll('.decision-buttons button,#dialog-form button[type="submit"]').forEach(b=>b.disabled=false);}
}
function reviewModal(action){
 const r=state.record;if(!r)return;
 const isEdit=action==='corrected',isReset=action==='pending';
 const note=drafts.get(r.id)??r.note;
 const choices=isEdit?`<div class="checks">${state.rubrics.map(x=>`<label class="choice"><input type="checkbox" name="label" value="${x.code}" ${r.labels.includes(x.code)?'checked':''}>${esc(x.title)}</label>`).join('')}</div>`:'';
 const label=isEdit?'Исправить рубрики':isReset?'Вернуть в очередь':'Отклонить предложение';
 modal(label,`<p>${esc(r.title)} · ${esc(r.catalog_id)}</p>${choices}${isReset?'<p>Предыдущее решение сохранится в журнале.</p>':''}<label>Комментарий<textarea name="note" maxlength="2000" rows="2" class="field note-input">${esc(note)}</textarea></label>`,isEdit?'Сохранить рубрики':label,async form=>{
  const labels=new FormData(form).getAll('label');
  if(isEdit && (!labels.length || (labels.length===1 && labels[0]===r.first)))throw Error('Выберите новый набор рубрик. Для согласия с первой рубрикой используйте «Подтвердить».');
  await decide(r,action,labels,form.elements.note.value);
 });
}
function exportModal(){
 modal('Экспорт в Excel',`<p>В книгу войдут предложения модели, решения библиографов и комментарии.</p><label class="choice"><input type="radio" name="exportScope" value="all" checked>Весь каталог · ${n(state.stats.total)}</label><label class="choice"><input type="radio" name="exportScope" value="reviewed">Только проверенные · ${n(state.stats.reviewed)}</label>`,'Скачать XLSX',async form=>{
  const submit=form.querySelector('[type="submit"]');submit.disabled=true;submit.textContent='Подготовка…';
  try{
   const res=await fetch('/api/export?scope='+form.elements.exportScope.value,{credentials:'same-origin'});
   if(!res.ok)throw Error('Не удалось сформировать файл. Повторите экспорт.');
   const url=URL.createObjectURL(await res.blob()),a=document.createElement('a');
   a.href=url;a.download='Кадротека — решения.xlsx';a.click();setTimeout(()=>URL.revokeObjectURL(url),15000);dismiss();toast('Книга Excel готова');
  }finally{submit.disabled=false;submit.textContent='Скачать XLSX';}
 });
}
async function loadHistory(){
 const seq=++state.queueSeq;byId('view').innerHTML='<div class="panel loading">Загрузка журнала…</div>';
 const h=await api('history?page='+state.historyPage);if(seq!==state.queueSeq)return;
 state.historyPage=h.page;
 byId('view').innerHTML=`<section class="panel fullpanel journal"><div class="heading-row"><h2>История изменений</h2><span class="pill">${n(h.total)}</span></div>${h.items.length?h.items.map(e=>`<article class="journal-item"><span class="section-icon">${icon(e.state==='pending'?'undo':e.state==='corrected'?'edit':e.state==='rejected'?'x':'check')}</span><div><h3><button data-open-record="${e.record}">${esc(e.title)}</button></h3><p>${esc(e.labels.map(title).join('; '))}</p>${e.note?`<p>${esc(e.note)}</p>`:''}<small class="dim">${esc(e.actor_name)} · ${esc(dateTime(e.at))} · Версия ${e.revision}</small></div>${badge(e.state)}</article>`).join(''):empty('history','Решений пока нет','Здесь появятся подтверждения, исправления и возвраты в очередь.',button('to-queue','Перейти к проверке','arrow'))}${h.total?pageControls(h.page,h.size,h.total,'history'):''}</section>`;
}
function drawRubrics(){
 const rows=state.stats?.classes||[];
 byId('view').innerHTML=`<div class="rubric-grid">${state.rubrics.map(r=>{const entry=rows.find(x=>x.code===r.code);return `<button class="rubric-card" data-rubric="${r.code}"><span class="section-icon">${icon('book')}</span><h3>${esc(r.title)}</h3><p>${esc(r.examples)}</p><footer>Записей: ${n(entry?.total||0)} ${icon('arrow')}</footer></button>`;}).join('')}</div>`;
}
function loginScreen(){
 document.body.innerHTML=`<main class="login"><img src="/static/assets/mark.svg" alt=""><h1>Кадротека</h1><p class="dim">Вход в рабочее пространство</p><form id="login-form"><label>Имя пользователя<input required class="field" name="login" autocomplete="username"></label><label>Пароль<input required class="field" type="password" name="password" autocomplete="current-password"></label><p id="login-error" class="form-error" role="alert"></p><button class="btn primary">Войти</button></form></main>`;
 byId('login-form').onsubmit=async e=>{e.preventDefault();const form=e.target;try{await api('login',{method:'POST',body:JSON.stringify(Object.fromEntries(new FormData(form)))});location.reload();}catch(err){byId('login-error').textContent=errorText(err);}};
}
async function action(name){
 if(name==='menu'){byId('side').classList.add('open');byId('scrim').hidden=false;return;}
 if(name==='close'){dismiss();return;}
 if(name==='export'){if(state.stats)exportModal();return;}
 if(name==='to-queue'){await navigate('queue');return;}
 if(name==='filters'){state.filters=!state.filters;drawFilters();return;}
 if(name==='priority'||name==='nopriority'){state.priority=name==='priority';state.page=1;drawFilters();await loadQueue();return;}
 if(name==='clear-filters'){await navigate(state.view);return;}
 if(name==='back'){
  state.mobile=false;byId('desk').classList.remove('mobile-detail');
  document.querySelector('.record.active')?.focus();
  return;
 }
 if(name==='previous-record'||name==='next-record'){
  if(!state.record||!state.list)return;
  const step=name==='next-record'?1:-1, list=state.list, at=list.items.findIndex(x=>x.id===state.record.id);
  const target=list.items[at+step];
  if(target)await selectRecord(target.id,state.mobile);
  else{state.page+=step;await loadQueue(null,false,step===1?0:list.size-1);}
  return;
 }
 if(name==='retry'){await loadQueue();return;}
 if(name.startsWith('queue-')){state.page+=name.endsWith('next')?1:-1;await loadQueue();return;}
 if(name.startsWith('history-')){state.historyPage+=name.endsWith('next')?1:-1;await loadHistory();return;}
 if(name==='bookmark'){await bookmark();return;}
 if(name==='note'){const note=byId('record-note');note.hidden=false;note.focus();return;}
 if(name==='accept'&&state.record){await decide(state.record,'accepted',[],drafts.get(state.record.id)??state.record.note);return;}
 if(name==='edit'||name==='reject'||name==='reopen'){reviewModal({edit:'corrected',reject:'rejected',reopen:'pending'}[name]);}
}
document.addEventListener('click',async e=>{
 const b=e.target.closest('button,[data-action]');
 try{
  if(e.target===byId('scrim')){closeMenu();return;}
  if(!b)return;
  if(b.dataset.workload){await navigate('queue',{workload:b.dataset.workload});return;}
  if(b.dataset.view){await navigate(b.dataset.view);return;}
  if(b.dataset.action){await action(b.dataset.action);return;}
  if(b.dataset.id){await selectRecord(Number(b.dataset.id),true);return;}
  if(b.dataset.rubric){await navigate('queue',{rubric:b.dataset.rubric});return;}
  if(b.dataset.openRecord){await navigate('queue',{recordId:Number(b.dataset.openRecord)});return;}
  if(b.id==='logout'){await api('logout',{method:'POST',body:'{}'});location.reload();}
 }catch(err){toast(errorText(err),true);}
});
document.addEventListener('input',e=>{
 if(e.target.id==='search'){state.search=e.target.value;state.page=1;clearTimeout(searchTimer);searchTimer=setTimeout(()=>loadQueue(),180);}
 if(e.target.id==='record-note'&&state.record)drafts.set(state.record.id,e.target.value);
});
document.addEventListener('change',async e=>{
 if(!['filter-rubric','filter-state'].includes(e.target.id))return;
 if(e.target.id==='filter-rubric')state.rubric=e.target.value;else state.scope=e.target.value;
 state.page=1;drawFilters();await loadQueue();
});
document.addEventListener('submit',async e=>{
 if(e.target.id!=='dialog-form')return;e.preventDefault();
 try{byId('dialog-error').textContent='';await dialogSubmit(e.target);}catch(err){if(byId('dialog').open)byId('dialog-error').textContent=errorText(err);else toast(errorText(err),true);}
});
document.addEventListener('keydown',e=>{
 if(e.key==='Escape'){closeMenu();return;}
 if(e.key==='/' && !e.ctrlKey && !e.metaKey && !byId('dialog')?.open && !['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName) && byId('search')?.offsetWidth){e.preventDefault();byId('search').focus();}
});
async function start(){
 hydrate();
 try{
  const s=await api('session');Object.assign(state,{csrf:s.csrf,user:s.user,rubrics:s.rubrics,team:s.team});
  if(!s.user){loginScreen();return;}
  byId('profile-name').textContent=s.user.name;byId('avatar').textContent=s.user.name.slice(0,1).toLocaleUpperCase('ru');
  byId('profile-type').textContent='Библиограф';byId('logout').hidden=!s.team;
  await updateStats();await navigate('queue');
 }catch(err){byId('view').innerHTML=empty('info','Каталог не открылся',errorText(err),'<button class="btn secondary" id="reload">Повторить</button>');byId('reload').onclick=()=>location.reload();}
}
start();
