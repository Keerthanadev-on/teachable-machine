// Stub auth - no backend needed for this frontend-only deployment
export function useAuth() {
  return {
    user: null,
    isAuthenticated: false,
    logout: async () => {},
  };
}
