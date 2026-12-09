import test from 'node:test';
import assert from 'node:assert/strict';
import {
  COLLEGE_COUNSELING_CONTACT,
  getVisibleSupportResources,
} from '../src/config/supportResources.ts';

test('default COLLEGE_COUNSELING_CONTACT is empty and renders no TODO placeholder', () => {
  assert.equal(COLLEGE_COUNSELING_CONTACT, '');
  const list = getVisibleSupportResources();
  assert.equal(list.length, 3);
  for (const item of list) {
    assert.ok(!item.contact.toUpperCase().includes('TODO'));
    assert.ok(!item.label.toLowerCase().includes('college counseling'));
  }
  assert.equal(list[0].contact, '14416 or 1-800-891-4416');
  assert.equal(list[1].contact, 'Call 112');
});

test('TODO-prefixed or whitespace counseling contact is filtered out', () => {
  for (const placeholder of [
    '',
    '   ',
    'TODO_COLLEGE_COUNSELING_CONTACT',
    'todo: add room number',
  ]) {
    const list = getVisibleSupportResources(placeholder);
    assert.equal(list.length, 3);
    assert.ok(list.every((r) => !r.contact.toUpperCase().includes('TODO')));
  }
});

test('non-empty real counseling contact appears in position 3 before trusted support', () => {
  const list = getVisibleSupportResources('Room 204, Student Welfare Cell');
  assert.equal(list.length, 4);
  assert.equal(list[2].label, 'Your college counseling cell');
  assert.equal(list[2].contact, 'Room 204, Student Welfare Cell');
  assert.equal(list[3].label, 'Trusted support');
});
