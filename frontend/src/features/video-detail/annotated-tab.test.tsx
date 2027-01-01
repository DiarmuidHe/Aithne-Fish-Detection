import { render, screen } from '@testing-library/react';
import { expect, it } from 'vitest';

import type { Video } from '@/api/types';

import { AnnotatedTab } from './annotated-tab';

const show = (video: Partial<Video>) =>
  render(
    <AnnotatedTab
      video={{ id: 'one', annotated_at: null, annotation_state: null, annotation_error: null, ...video } as Video}
    />,
  );

it('says that the video is being drawn', () => {
  show({ annotation_state: 'working' });
  expect(screen.getByText('Drawing the annotated video')).toBeTruthy();
});

it('gives the reason when there is nothing to show', () => {
  show({ annotation_state: 'failed', annotation_error: 'The reason.' });
  expect(screen.getByText('The reason.')).toBeTruthy();
});

it('keeps showing the previous copy after a failed attempt', () => {
  const { container } = show({
    annotation_state: 'failed', annotation_error: 'The reason.', annotated_at: '2027-01-01T10:00:00Z',
  });
  expect(container.querySelector('video')).toBeTruthy();
  expect(screen.getByText(/The reason\./)).toBeTruthy();
});
