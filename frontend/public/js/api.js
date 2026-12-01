// Centralized API client with JWT authentication and error handling
(function () {
  var TOKEN_KEY = "pcp_token";

  function getToken() {
    try {
      return localStorage.getItem(TOKEN_KEY) || "";
    } catch (e) {
      return "";
    }
  }

  function setToken(token) {
    try {
      if (token) {
        localStorage.setItem(TOKEN_KEY, token);
      } else {
        localStorage.removeItem(TOKEN_KEY);
      }
    } catch (e) {}
  }

  function apiUrl(path) {
    var base = (window.APP_CONFIG && window.APP_CONFIG.API_BASE_URL) || "";
    if (!path.startsWith("/")) {
      path = "/" + path;
    }
    return base + path;
  }

  async function apiFetch(path, options) {
    options = options || {};
    var headers = Object.assign({}, options.headers || {});
    var token = getToken();
    if (token && !headers["Authorization"]) {
      headers["Authorization"] = "Bearer " + token;
    }
    if (options.body && typeof options.body === "string" && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }
    var resp = await fetch(apiUrl(path), Object.assign({}, options, {
      headers: headers,
      credentials: "include"
    }));
    if (resp.status === 401 && !path.includes("/login") && !path.includes("/register")) {
      setToken("");
      window.location.href = "/login.html";
      throw new Error("Session expired. Please sign in again.");
    }
    return resp;
  }

  window.PCP_API = {
    getToken: getToken,
    setToken: setToken,
    apiUrl: apiUrl,
    apiFetch: apiFetch
  };
})();
