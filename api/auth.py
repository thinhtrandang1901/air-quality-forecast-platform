
import re

from fastapi import (
    APIRouter,
    HTTPException,
    Request,
    Depends
)

from pydantic import BaseModel, Field

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError

from api.database import (
    get_user_by_id,
    get_user_by_username,
    create_user,
    update_user_password
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

router = APIRouter(
    prefix="/auth",
    tags=["Authentication"]
)

password_hasher = PasswordHasher()


# ============================================================
# 2. REQUEST MODELS
# ============================================================

class RegisterRequest(BaseModel):

    full_name: str = Field(
        min_length=2,
        max_length=100
    )

    username: str = Field(
        min_length=4,
        max_length=30
    )

    password: str = Field(
        min_length=8,
        max_length=128
    )

    confirm_password: str = Field(
        min_length=8,
        max_length=128
    )


class LoginRequest(BaseModel):

    username: str

    password: str


class ChangePasswordRequest(BaseModel):

    current_password: str

    new_password: str = Field(
        min_length=8,
        max_length=128
    )

    confirm_password: str = Field(
        min_length=8,
        max_length=128
    )


# ============================================================
# 3. PUBLIC USER INFORMATION
# ============================================================

def public_user(user):

    return {
        "id": user["id"],
        "full_name": user["full_name"],
        "username": user["username"],
        "created_at": str(user["created_at"])
    }


# ============================================================
# 4. REQUIRE LOGIN
# ============================================================

def require_user(request: Request):

    user_id = request.session.get("user_id")

    if not user_id:

        raise HTTPException(
            status_code=401,
            detail="Bạn cần đăng nhập để sử dụng chức năng này."
        )

    user = get_user_by_id(user_id)

    if not user:

        request.session.clear()

        raise HTTPException(
            status_code=401,
            detail="Phiên đăng nhập không hợp lệ."
        )

    return user


# ============================================================
# 5. REGISTER
# ============================================================

@router.post("/register")
def register(
    payload: RegisterRequest,
    request: Request
):

    full_name = payload.full_name.strip()
    username = payload.username.strip().lower()

    if len(full_name) < 2:

        raise HTTPException(
            status_code=400,
            detail="Họ tên không hợp lệ."
        )

    if not re.fullmatch(
        r"[a-zA-Z0-9_]{4,30}",
        username
    ):

        raise HTTPException(
            status_code=400,
            detail="Tên đăng nhập chỉ được chứa chữ, số và dấu gạch dưới."
        )

    if payload.password != payload.confirm_password:

        raise HTTPException(
            status_code=400,
            detail="Mật khẩu xác nhận không khớp."
        )

    if payload.password != payload.password.strip():

        raise HTTPException(
            status_code=400,
            detail="Mật khẩu không được có khoảng trắng ở đầu hoặc cuối."
        )

    if get_user_by_username(username):

        raise HTTPException(
            status_code=409,
            detail="Tên đăng nhập đã tồn tại."
        )

    password_hash = password_hasher.hash(
        payload.password
    )

    try:

        user_id = create_user(
            full_name,
            username,
            password_hash
        )

    except Exception as error:

        # Handle concurrent duplicate registration.
        if get_user_by_username(username):

            raise HTTPException(
                status_code=409,
                detail="Tên đăng nhập đã tồn tại."
            )

        raise error

    request.session.clear()

    request.session["user_id"] = user_id

    user = get_user_by_id(user_id)

    return {
        "message": "Đăng ký thành công.",
        "user": public_user(user)
    }


# ============================================================
# 6. LOGIN
# ============================================================

@router.post("/login")
def login(
    payload: LoginRequest,
    request: Request
):

    username = payload.username.strip().lower()

    user = get_user_by_username(username)

    if not user:

        raise HTTPException(
            status_code=401,
            detail="Tên đăng nhập hoặc mật khẩu không chính xác."
        )

    try:

        password_hasher.verify(
            user["password_hash"],
            payload.password
        )

    except VerificationError:

        raise HTTPException(
            status_code=401,
            detail="Tên đăng nhập hoặc mật khẩu không chính xác."
        )

    if password_hasher.check_needs_rehash(
        user["password_hash"]
    ):

        update_user_password(
            user["id"],
            password_hasher.hash(payload.password)
        )

    request.session.clear()

    request.session["user_id"] = user["id"]

    return {
        "message": "Đăng nhập thành công.",
        "user": public_user(user)
    }


# ============================================================
# 7. LOGOUT
# ============================================================

@router.post("/logout")
def logout(request: Request):

    request.session.clear()

    return {
        "message": "Đăng xuất thành công."
    }


# ============================================================
# 8. CURRENT USER
# ============================================================

@router.get("/me")
def get_current_user(
    user=Depends(require_user)
):

    return {
        "user": public_user(user)
    }


# ============================================================
# 9. CHANGE PASSWORD
# ============================================================

@router.post("/change-password")
def change_password(
    payload: ChangePasswordRequest,
    user=Depends(require_user)
):

    if payload.new_password != payload.confirm_password:

        raise HTTPException(
            status_code=400,
            detail="Mật khẩu mới xác nhận không khớp."
        )

    if payload.new_password != payload.new_password.strip():

        raise HTTPException(
            status_code=400,
            detail="Mật khẩu mới không được có khoảng trắng ở đầu hoặc cuối."
        )

    if payload.new_password == payload.current_password:

        raise HTTPException(
            status_code=400,
            detail="Mật khẩu mới phải khác mật khẩu hiện tại."
        )

    try:

        password_hasher.verify(
            user["password_hash"],
            payload.current_password
        )

    except VerificationError:

        raise HTTPException(
            status_code=400,
            detail="Mật khẩu hiện tại không chính xác."
        )

    new_hash = password_hasher.hash(
        payload.new_password
    )

    update_user_password(
        user["id"],
        new_hash
    )

    return {
        "message": "Đổi mật khẩu thành công. Vui lòng đăng nhập lại."
    }
