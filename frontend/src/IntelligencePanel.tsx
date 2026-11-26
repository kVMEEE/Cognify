import {useEffect,useState} from 'react';
import {api} from './api';

export interface IntelligenceStatus {
 status:string;offline_mode:boolean;problems:string[];missing_dependencies:string[];
 tiers:Record<string,{model:string;configured:boolean;last_check?:{passed:boolean;error?:string}}>;
 use_neural_retrieval:boolean;use_docling:boolean;vision_model:string;model_api_base:string;langfuse_enabled:boolean;
}
const presets:Record<string,string[]>={openai:['openai/gpt-5.4-mini','openai/gpt-5.4-mini','openai/gpt-5.4'],gemini:['gemini/gemini-3.5-flash-lite','gemini/gemini-3.5-flash-lite','gemini/gemini-3.8-flash'],anthropic:['anthropic/claude-haiku-4-5','anthropic/claude-sonnet-4-5','anthropic/claude-opus-4-5']};

export function IntelligencePanel({changed}:{changed:()=>void}){
 const [status,setStatus]=useState<IntelligenceStatus|null>(null),[provider,setProvider]=useState('openai'),[secret,setSecret]=useState(''),[busy,setBusy]=useState(''),[error,setError]=useState('');
 const [form,setForm]=useState({model_classifier:presets.openai[0],model_efficient:presets.openai[1],model_advanced:presets.openai[2],vision_model:'',model_api_base:'',offline_mode:false,use_neural_retrieval:true,use_docling:true,langfuse_enabled:false});
 async function load(){const s=await api<IntelligenceStatus>('/intelligence');setStatus(s);setForm({model_classifier:s.tiers.classifier.model,model_efficient:s.tiers.efficient.model,model_advanced:s.tiers.advanced.model,vision_model:s.vision_model,model_api_base:s.model_api_base,offline_mode:s.offline_mode,use_neural_retrieval:s.use_neural_retrieval,use_docling:s.use_docling,langfuse_enabled:s.langfuse_enabled});const p=s.tiers.efficient.model.split('/')[0];if(p in presets)setProvider(p)}
 useEffect(()=>{void load().catch(e=>setError(e.message))},[]);
 async function run(label:string,fn:()=>Promise<void>){setBusy(label);setError('');try{await fn();changed()}catch(e){setError(e instanceof Error?e.message:String(e))}finally{setBusy('')}}
 return <div className="intelligence-panel"><p>Connect real models for semantic extraction, synthesized answers, assessment planning, generation and evaluation. Credentials are saved in the backend’s local .env file and are never returned to the browser.</p>{error&&<div role="alert" className="error-banner">{error}</div>}{status&&<div className={status.status==='ready'?'review-note ai-ready':'review-note'}><strong>Intelligence status: {status.status.replaceAll('_',' ')}</strong>{status.problems.map(p=><p key={p}>{p}</p>)}</div>}
 <form onSubmit={e=>{e.preventDefault();void run('Saving configuration',async()=>{setStatus(await api('/intelligence/configuration','POST',{...form,credential_provider:provider,api_key:secret}));setSecret('')})}}>
 <label>Hosted provider<select value={provider} onChange={e=>{const p=e.target.value;setProvider(p);setForm({...form,model_classifier:presets[p][0],model_efficient:presets[p][1],model_advanced:presets[p][2]})}}>{Object.keys(presets).map(p=><option key={p} value={p}>{p}</option>)}</select></label>
 <label>Provider API key<input type="password" autoComplete="off" value={secret} placeholder="Enter a key, or leave blank to keep the configured key" onChange={e=>setSecret(e.target.value)}/></label>
 <p className="setup-hint">Model IDs below are editable examples. Your account must have access to them. You can also edit backend/.env locally and use Reload local configuration.</p>
 {(['model_classifier','model_efficient','model_advanced','vision_model'] as const).map(field=><label key={field}>{field.replace('model_','').replace('_model','')} model{field==='vision_model'?' (optional)':''}<input value={form[field]} onChange={e=>setForm({...form,[field]:e.target.value})} required={field!=='vision_model'}/></label>)}
 <details><summary>Advanced configuration</summary><label>Custom provider API base (optional)<input value={form.model_api_base} onChange={e=>setForm({...form,model_api_base:e.target.value})}/></label>{(['use_neural_retrieval','use_docling','langfuse_enabled','offline_mode'] as const).map(field=><label className="check-label" key={field}><input type="checkbox" checked={form[field]} onChange={e=>setForm({...form,[field]:e.target.checked})}/>{field==='offline_mode'?'Explicit diagnostic mode: extracted quotes and template exercises':field.replaceAll('_',' ')}</label>)}</details>
 <button className="primary full" disabled={!!busy}>{busy||'Save model configuration'}</button></form>
 <div className="model-actions"><button className="secondary" disabled={!!busy} onClick={()=>void run('Reloading',async()=>{setStatus(await api('/intelligence/reload','POST'));await load()})}>Reload local configuration</button><button className="secondary" disabled={!!busy} onClick={()=>void run('Testing model connections',async()=>setStatus(await api('/intelligence/test','POST')))}>Test all model tiers</button></div><p className="setup-hint">Connection tests make small provider calls and may incur usage charges. Green checks require a successful structured response from each configured model.</p>
 {status&&<div className="model-checks">{Object.entries(status.tiers).map(([tier,t])=><div key={tier}><strong>{tier}</strong><span>{t.model}</span><small>{t.last_check?.passed?'Verified structured response':t.last_check?.error|| (t.configured?'Credential configured; not verified':'Credential missing')}</small></div>)}</div>}
 </div>
}

