import os 
import logging
from authlib.integrations.starlette_client import OAuth #oauth helps connect our application with Google Login.
from authlib.integrations.base_client.errors import  OAuthError
from fastapi import APIRouter, Request
from fastapi.responses import  RedirectResponse
from dotenv import load_dotenv

load_dotenv()
logger=logging.getLogger(__name__)
router=APIRouter()

oauth=OAuth()

oauth.register(
    name="google",
    client_id=os.getenv("GOOGLE_CLIENT_ID"),
    client_secret=os.getenv("GOOGLE_CLIENT_SECRET"),
    server_metadata_url=(
        "https://accounts.google.com/.well-known/openid-configuration"
    ),
    client_kwargs={
        "scope": "openid email profile"
    },
)


@router.get("/auth/google/login")
async def google_login(req:Request):

    redirect_uri= req.url_for("google_callback")
    return await oauth.google.authorize_redirect(
        req,
        redirect_uri
    )


@router.get("/auth/google/callback", name="google_callback")
async def google_callback(req:Request):

    #case1: Google returned an error: such as access denied
    provider_error= req.query_params.get("error")

    if provider_error:
        logger.warning(
            "Google OAuth Was Not Completed. Provider Error: %s",
            provider_error,
        )

        req.session["auth_error"]=(
            "Google Sign-In Was Cancelled Or Denied."
        )

        return RedirectResponse(url="/",
                                status_code=303)

    try:
        #Exchange Authorization Code For Tokens
        token=await oauth.google.authorize_access_token(req)

        #Get Verified User Info from the ID token.
        user_info = token.get("userinfo")

        #validate the required identity is present.
        if not user_info or not user_info.get("sub"):
            raise ValueError("Google's User Information Is Missing")

        # Clear old session data only after OAuth validation.
        req.session.clear()



        #save the required user information.
        req.session["user"]={
            "google_id":user_info["sub"],
            "name":user_info.get("name"),
            "email":user_info.get("email"),
            "picture":user_info.get("picture"),
        } # we used .get() here because if the google returns none for any field we will not get the KeyError

        #removes any previous login error:
        req.session.pop("auth_error", None)

        return RedirectResponse(
            url="/",
            status_code=303
        )
    except OAuthError:
        logger.exception("Google OAuth Authentication Failed.")

        req.session["auth_error"]=("Google Authentication Failed. Please!!! Try Again.")

        return RedirectResponse(
            url="/",
            status_code=303
        )

    except  Exception:
        logger.exception("Unexpected Google OAuth Callback Error")
        req.session["auth_error"]=(
            "Something Went Wrong During Sign-In. Please Try Again."
        )

        return RedirectResponse(
            url="/",
            status_code=303
        )


@router.get("/auth/me")
async def me(req: Request):
    error = req.session.pop("auth_error", None)
    user = req.session.get("user")

    if not user:
        return {
            "authenticated": False,
            "error": error
        }

    return {
        "authenticated": True,
        "user": user,
        "error": error
    }


@router.get("/auth/logout")
async def logout(req:Request):

    req.session.clear()

    return RedirectResponse(
        url="/",
        status_code=303
    )