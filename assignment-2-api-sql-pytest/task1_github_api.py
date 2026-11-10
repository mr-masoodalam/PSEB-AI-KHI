import requests


GITHUB_USERNAMES = ["octocat", "torvalds", "gaearon"]
GITHUB_API_URL = "https://api.github.com/users/{}"


def fetch_github_user(username):
    """Return a GitHub user's login and public repository count."""
    url = GITHUB_API_URL.format(username)

    try:
        response = requests.get(url, timeout=10)

        # Check the HTTP status before attempting to read the response data.
        if response.status_code != 200:
            print(
                f"Could not fetch {username}: "
                f"HTTP status {response.status_code}"
            )
            return None

        user_data = response.json()
        return {
            "login": user_data["login"],
            "public_repos": user_data["public_repos"],
        }

    except requests.RequestException as error:
        print(f"Request failed for {username}: {error}")
    except (ValueError, KeyError) as error:
        print(f"Could not process the response for {username}: {error}")

    return None


def main():
    for username in GITHUB_USERNAMES:
        user = fetch_github_user(username)

        if user is not None:
            print(f"Login: {user['login']}")
            print(f"Public repositories: {user['public_repos']}")
            print("-" * 35)


if __name__ == "__main__":
    main()
