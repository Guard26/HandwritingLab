import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readAppearance,palettes} from '../src/appearance.ts';

test('appearance survives reload and defaults safely for restricted storage',()=>{
  const defaults={mode:'system',accent:'indigo'};
  assert.equal(Object.keys(palettes).length,6);
  for(const raw of ['{','null','{"mode":"auto","accent":"constructor"}']){
    globalThis.localStorage={getItem:()=>raw};
    assert.deepEqual(readAppearance(),defaults);
  }
  const preference={mode:'dark',accent:'clay'};
  globalThis.localStorage={getItem:()=>JSON.stringify(preference)};
  assert.deepEqual(readAppearance(),preference);
  globalThis.localStorage={getItem(){throw Error('blocked')}};
  assert.deepEqual(readAppearance(),defaults);
});

test('each accent has readable text on the surface and primary button',()=>{
  function luminance(hex){
    const [r,g,b]=hex.match(/../g).map(c=>parseInt(c,16)/255)
      .map(v=>v<=0.04045?v/12.92:((v+0.055)/1.055)**2.4);
    return 0.2126*r+0.7152*g+0.0722*b+0.05;
  }
  for(const {light,dark} of Object.values(palettes)){
    assert(luminance('ffffff')/luminance(light.slice(1))>=4.5);
    for(const base of ['181e29','101722']){
      assert(luminance(dark.slice(1))/luminance(base)>=4.5);
    }
  }
});
