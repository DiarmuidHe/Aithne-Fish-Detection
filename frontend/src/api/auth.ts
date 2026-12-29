import { postJson, request } from './client';

export interface User {
  id: string;
  username: string;
}

/** `user` is null when nobody is signed in; that is an answer, not an error. */
export interface Session {
  user: User | null;
}

export function fetchSession(): Promise<Session> {
  return request<Session>('/auth/me');
}

export function login(username: string, password: string): Promise<Session> {
  return postJson<Session>('/auth/login', { username, password });
}

export function logout(): Promise<void> {
  return request<void>('/auth/logout', { method: 'POST' });
}

export function changePassword(currentPassword: string, newPassword: string): Promise<Session> {
  return postJson<Session>('/auth/password', {
    current_password: currentPassword,
    new_password: newPassword,
  });
}
