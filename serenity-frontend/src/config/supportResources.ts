/**
 * Single configuration constant for support & crisis resources shown in disclaimers.
 *
 * To show a college counseling row in the UI, replace the empty string below
 * with your institution's counseling contact (for example, phone/email/office
 * hours). When empty or starting with "TODO", the row is automatically hidden
 * so users never see an unfinished placeholder.
 */
export const COLLEGE_COUNSELING_CONTACT = '';

export type SupportResource = {
  label: string;
  contact: string;
};

export function getVisibleSupportResources(
  collegeContact: string = COLLEGE_COUNSELING_CONTACT,
): SupportResource[] {
  const resources: SupportResource[] = [
    {
      label: 'Tele-MANAS (free, 24x7, multiple languages)',
      contact: '14416 or 1-800-891-4416',
    },
    {
      label: 'In immediate danger',
      contact: 'Call 112',
    },
  ];

  const trimmed = collegeContact.trim();
  if (trimmed.length > 0 && !trimmed.toUpperCase().startsWith('TODO')) {
    resources.push({
      label: 'Your college counseling cell',
      contact: trimmed,
    });
  }

  resources.push({
    label: 'Trusted support',
    contact: 'Please talk to a trusted person, a counselor, or a doctor.',
  });

  return resources;
}

export const SUPPORT_DISCLAIMER = {
  notice:
    'Serenity is a student self-reflection and awareness tool, not a diagnostic or clinical tool, and it does not replace professional help.',
  distressPrompt:
    'If you feel unsafe or in distress, please reach out right away:',
} as const;

export function scoreSourceLabel(
  source: 'heuristic' | 'random_forest' | null | undefined,
): string {
  return source === 'random_forest'
    ? 'Score from a trained model'
    : 'Score from a transparent weighted check-in formula';
}
