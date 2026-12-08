// Browser-independent logic smoke check. Does not substitute for a browser recording.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const root=path.resolve(__dirname,'..');
const source=fs.readFileSync(path.join(root,'ui/index.html'),'utf8').split('<script>')[1].split('</script>')[0].replace("showTab('compare');compare();",'');
const features=JSON.parse(fs.readFileSync(path.join(root,'docs/interface_verification.json'),'utf8')).real_feature_array;
assert.equal(features.length,93);
async function check(fail){
 const elements={};const calls=[];
 const context=vm.createContext({JSON,Number,String,Array,Error,document:{getElementById(id){return elements[id]??=( {value:'',textContent:'',disabled:false,className:''});}},fetch:async(url,opts)=>{calls.push(url);if(url==='api/example')return {ok:!fail,json:async()=>fail?{error:'Example unavailable'}:{features,txId:54751137,time_step:35,observed_label:'licit',note:'real example'}};assert.equal(url,'api/predict');assert.deepEqual(JSON.parse(opts.body).features,features);return {ok:true,json:async()=>({score:.020135866478085518,display_label:'below review threshold'})};}});
 vm.runInContext(source,context);
 // Deliberately retain stale valid input when loading fails: it must not be scored.
 if(fail)context.document.getElementById('features').value=JSON.stringify(features);
 await vm.runInContext('runVerifiedExample()',context);
 assert.deepEqual(calls,fail?['api/example']:['api/example','api/predict']);
 assert.equal(elements.demoExample.disabled,false);
 if(!fail)assert.ok(elements.prediction.textContent.includes('0.020135866478085518'));
}
(async()=>{await check(false);await check(true);console.log('PASS: one-click load→predict; failed load blocks stale-input inference. No browser execution claimed.');})().catch(e=>{console.error(e);process.exitCode=1;});
