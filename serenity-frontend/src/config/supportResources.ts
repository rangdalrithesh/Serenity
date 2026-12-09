/**
 * Single configuration constant for support & crisis resources shown in disclaimers.
 * Update numbers and the college counseling contact here in one place.
 */
export const COLLEGE_COUNSELING_CONTACT = 'TODO_COLLEGE_COUNSELING_CONTACT';

export const SUPPORT_DISCLAIMER = {
  notice:
    'Serenity is a student self-reflection and awareness tool, not a diagnostic or clinical tool, and it does not replace professional help.',
  distressPrompt:
    'If you feel unsafe or in distress, please reach out right away:',
  resources: [
    {
      label: 'Tele-MANAS (free, 24x7, multiple languages)',
      contact: '14416 or 1-800-891-4416',
    },
    {
      label: 'In immediate danger',
      contact: 'Call 112',
    },
    {
      label: 'Your college counseling cell',
      contact: COLLEGE_COUNSELING_CONTACT,
    },
    {
      label: 'Trusted support',
      contact: 'Please talk to a trusted person, a counselor, or a doctor.',
    },
  ],
} as const;

export function scoreSourceLabel(
  source: 'heuristic' | 'random_forest' | null | undefined,
): string {
  return source === 'random_forest'
    ? 'Score from a trained model'
    : 'Score from a transparent weighted check-in formula';
}
