const {chromium}=await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
import {resolve} from 'node:path';
import assert from 'node:assert/strict';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH});
const page=await browser.newPage({viewport:{width:1280,height:900},acceptDownloads:true});
const errors=[];page.on('pageerror',e=>errors.push(e.message));page.setDefaultTimeout(12000);
try {
 await page.goto(`${process.env.PRACTICE_UI_URL || 'http://127.0.0.1:5188/tests/ui/practice.html'}?practice&run=${crypto.randomUUID()}`);
 await page.getByRole('button',{name:'Open practice file',exact:true}).waitFor();
 await page.evaluate(()=>{ window.savedWriter=window.tokensmith.saveAppState; window.tokensmith.saveAppState=async()=>{throw new Error('Disk unavailable')} });
 await page.getByLabel('Open practice file').setInputFiles(resolve('tests/fixtures/assessment-pack.json'));
 await page.getByRole('button',{name:'Retry saving',exact:true}).waitFor();
 assert.equal(await page.getByRole('button',{name:'False',exact:true}).isDisabled(),true);
 assert.equal(await page.getByRole('button',{name:'Export practice record',exact:true}).isDisabled(),true);
 await page.evaluate(()=>{ window.tokensmith.saveAppState=window.savedWriter });
 await page.getByRole('button',{name:'Retry saving',exact:true}).click();
 await page.getByRole('button',{name:'False',exact:true}).waitFor();
 assert.equal(await page.getByRole('button',{name:'Complete practice',exact:true}).isDisabled(),true);
 assert.equal(await page.getByRole('button',{name:'Chat about this question',exact:true}).count(),0);
 await page.waitForTimeout(200);
 await page.getByRole('button',{name:'False',exact:true}).click();
 await page.getByRole('button',{name:'Next question',exact:true}).click();
 await page.getByLabel('Your explanation',{exact:true}).waitFor();
 const first=await page.evaluate(()=>window.practiceTest.state().practice.sessions[0]);
 assert.equal(first.questions[0].attempts.length,1);assert.equal(first.questions[0].attempts[0].observationVersion,1);
 assert.equal(first.questions[0].attempts[0].assisted,false);
 assert.ok(first.questions[0].attempts[0].visibleMs>0);
 assert.ok(first.questions[0].attempts[0].visibleMs<=first.questions[0].attempts[0].durationMs+20);
 assert.match(first.questions[0].attempts[0].feedback,/Response saved/);
 await page.reload();await page.getByLabel('Your explanation',{exact:true}).waitFor();
 await page.getByLabel('Your explanation',{exact:true}).fill('Keys are scattered, so a range may scan many buckets.');
 await page.getByRole('button',{name:'Submit response',exact:true}).click();
 await page.getByRole('button',{name:'Complete practice',exact:true}).click();
 await page.getByRole('heading',{name:'Your practice progress',exact:true}).waitFor();
 const s=await page.evaluate(()=>window.practiceTest.state().practice.sessions[0]);
 assert.ok(s.assessment.completedAt);assert.equal(s.questions[0].attempts[0].feedback.correct,true);
 assert.equal(s.questions[1].attempts[0].feedback,'Awaiting independent review.');
 assert.equal((await page.evaluate(()=>window.practiceTest.calls)).filter(c=>['question','discussion'].includes(c.kind)).length,0);
 page.on('dialog',d=>d.accept('P001'));
 const download=page.waitForEvent('download');await page.getByRole('button',{name:'Export practice record',exact:true}).click();
 await (await download).saveAs(process.env.PRACTICE_EXPORT_PATH || '/tmp/tokensmith-assessment-export.json');
 await page.screenshot({path:process.env.PRACTICE_SCREENSHOT_PATH || '/tmp/tokensmith-assessment.png',fullPage:true});
 // A failed durable save cannot advance; retry must not duplicate the answer.
 await page.getByRole('button',{name:'Choose topics',exact:true}).click();
 await page.getByLabel('Open practice file').setInputFiles(resolve('tests/fixtures/assessment-pack.json'));
 await page.getByRole('button',{name:'False',exact:true}).waitFor();
 await page.evaluate(()=>{ window.savedWriter=window.tokensmith.saveAppState; window.tokensmith.saveAppState=async()=>{throw new Error('Disk unavailable')} });
 await page.getByRole('button',{name:'False',exact:true}).click();
 await page.getByRole('button',{name:'Retry saving',exact:true}).waitFor();
 assert.equal(await page.getByLabel('Your explanation',{exact:true}).count(),0);
 await page.evaluate(()=>{ window.tokensmith.saveAppState=window.savedWriter });
 await page.getByRole('button',{name:'Retry saving',exact:true}).click();
 await page.getByRole('button',{name:'Next question',exact:true}).click();
 await page.getByLabel('Your explanation',{exact:true}).waitFor();
 const retried=await page.evaluate(()=>window.practiceTest.state().practice.sessions[0]);
 assert.equal(retried.questions[0].attempts.length,1);
 await page.getByLabel('Your explanation',{exact:true}).fill('Scattered keys need multiple bucket reads.');
 await page.getByRole('button',{name:'Submit response',exact:true}).click();
 await page.getByRole('button',{name:'Submit response',exact:true}).waitFor({state:'visible'});
 await page.evaluate(()=>{ window.tokensmith.saveAppState=async()=>{throw new Error('Disk unavailable')} });
 await page.getByRole('button',{name:'Complete practice',exact:true}).click();
 await page.getByRole('button',{name:'Retry saving',exact:true}).waitFor();
 assert.equal(await page.getByRole('heading',{name:'Your practice progress',exact:true}).count(),0);
 assert.equal(await page.getByRole('button',{name:'Export practice record',exact:true}).isDisabled(),true);
 await page.evaluate(()=>{ window.tokensmith.saveAppState=window.savedWriter });
 await page.getByRole('button',{name:'Retry saving',exact:true}).click();
 await page.getByRole('heading',{name:'Your practice progress',exact:true}).waitFor();
 assert.deepEqual(await page.evaluate(()=>window.practiceTest.state().practice.sessions[0].questions.map(q=>q.attempts.length)),[1,1]);
 // Retrying after leaving a failed submission must not navigate or generate in another session.
 await page.getByRole('button',{name:'Choose topics',exact:true}).click();
 await page.getByLabel('Open practice file').setInputFiles(resolve('tests/fixtures/assessment-pack.json'));
 await page.getByRole('button',{name:'False',exact:true}).waitFor();
 await page.evaluate(()=>{ window.tokensmith.saveAppState=async()=>{throw new Error('Disk unavailable')} });
 await page.getByRole('button',{name:'False',exact:true}).click();
 await page.getByRole('button',{name:'Retry saving',exact:true}).waitFor();
 await page.getByRole('button',{name:'Choose topics',exact:true}).click();
 await page.evaluate(()=>{ window.tokensmith.saveAppState=window.savedWriter });
 await page.getByRole('button',{name:'Retry saving',exact:true}).click();
 await page.getByRole('button',{name:'Retry saving',exact:true}).waitFor({state:'hidden'});
 assert.equal(await page.getByLabel('Open practice file').isEnabled(),true);
 assert.equal(await page.evaluate(()=>window.practiceTest.state().practice.activeSessionId),undefined);
 assert.deepEqual(errors,[]);console.log('PASS import, no help/key leakage, first response, restart, short answer, completion, export, no model calls.',JSON.stringify(s.questions.map(q=>q.attempts[0])));
 } catch (error) {
   console.error('Practice UI failure', { errors, screen: (await page.locator('body').innerText()).slice(0, 1800),
     session: await page.evaluate(() => window.practiceTest?.state().practice?.sessions?.map(s => [s.currentIndex, s.questions.length])) })
   throw error
 } finally {await browser.close()}
